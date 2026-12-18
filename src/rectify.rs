//! Street-level photos made into level, distortion-free views: a
//! panorama into several of them, a photo into one.
//!
//! Mapillary works out every photo's camera by structure from motion
//! (OpenSfM): its orientation (`computed_rotation`, an axis-angle vector
//! turning the world — east, north, up — into the camera's frame — right,
//! down, forward) and, for a perspective or fisheye camera, its lens
//! (`camera_parameters`: focal length over the picture's longer side, and
//! two radial distortion terms k1, k2). [`Camera::of`] reads them.
//!
//! A [`View`] is a pinhole camera of our own: level (no roll), looking at a
//! compass heading (degrees clockwise from true north) and a pitch (degrees
//! up from the horizon), with a horizontal field of view. [`render`] draws
//! it out of a photo by casting each of its pixels' rays into the world,
//! turning them into the photo's camera and projecting them by its model:
//! equirectangular for a spherical camera, OpenSfM's Brown model
//! (`r(1 + k1 r² + k2 r⁴)`) for a perspective one, its equidistant model
//! (`θ(1 + k1 θ² + k2 θ⁴)`) for a fisheye one.
//!
//! So a panorama becomes [`panorama_views`] (as many headings as asked for,
//! from north), and a photo the largest view at its own heading that its
//! picture covers whole ([`fit_view`]); both come out level whatever way the
//! camera leant, at about the photo's own resolution. A photo with no
//! worked-out rotation is turned by its heading alone, and said to be not
//! [`levelled`](Camera::levelled).

use image::{Rgb, RgbImage};
use serde_json::Value;

use crate::mapillary::Image;

/// How a camera's rays land on its picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Model {
    /// A 360° panorama, equirectangular: longitude across, latitude down.
    Spherical,
    /// A pinhole with radial distortion.
    Perspective,
    /// A fisheye, equidistant with radial distortion.
    Fisheye,
}

impl Model {
    /// Its name, as Mapillary's `camera_type` says it.
    pub fn name(self) -> &'static str {
        match self {
            Model::Spherical => "spherical",
            Model::Perspective => "perspective",
            Model::Fisheye => "fisheye",
        }
    }
}

/// A photo's camera.
#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    /// Its projection.
    pub model: Model,
    /// Its focal length over the picture's longer side (not used for a
    /// spherical camera).
    pub focal: f64,
    /// Its radial distortion, OpenSfM's k1 and k2.
    pub k1: f64,
    /// See `k1`.
    pub k2: f64,
    /// The world (east, north, up) to the camera (right, down, forward): its
    /// rows are the camera's axes in the world.
    pub rotation: [[f64; 3]; 3],
    /// Whether the rotation is the worked-out one; if not, it is the photo's
    /// heading alone, the camera taken as level, and views of it lean as it
    /// did.
    pub levelled: bool,
}

/// The rotation of an axis-angle vector (Rodrigues' formula).
pub fn axis_angle(v: [f64; 3]) -> [[f64; 3]; 3] {
    let angle = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if angle < 1e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let [x, y, z] = v.map(|c| c / angle);
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    [
        [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
        [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
        [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
    ]
}

/// The rotation of a level camera looking at `heading` degrees.
pub fn level(heading: f64) -> [[f64; 3]; 3] {
    let (s, c) = heading.to_radians().sin_cos();
    [[c, -s, 0.0], [0.0, 0.0, -1.0], [s, c, 0.0]]
}

fn apply(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

impl Camera {
    /// `image`'s camera, from what Mapillary said of it; why not, where it
    /// did not say enough (no camera type it knows, no lens of a perspective
    /// or fisheye camera, neither a rotation nor a heading).
    pub fn of(image: &Image) -> Result<Camera, String> {
        let kind = image
            .fields
            .get("camera_type")
            .and_then(Value::as_str)
            .unwrap_or(if image.is_pano { "spherical" } else { "" });
        let model = match kind {
            "spherical" | "equirectangular" => Model::Spherical,
            "perspective" => Model::Perspective,
            "fisheye" => Model::Fisheye,
            "" => return Err("Mapillary does not say what camera took it".into()),
            other => return Err(format!("its camera is of a kind not known here: {other}")),
        };
        let parameters: Vec<f64> = image
            .fields
            .get("camera_parameters")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default();
        let (focal, k1, k2) = match (model, parameters.as_slice()) {
            (Model::Spherical, _) => (0.0, 0.0, 0.0),
            (_, &[focal, k1, k2, ..]) if focal > 0.0 => (focal, k1, k2),
            (_, &[focal]) if focal > 0.0 => (focal, 0.0, 0.0),
            _ => return Err("Mapillary does not say what its lens is".into()),
        };
        let vector: Option<[f64; 3]> = image
            .fields
            .get("computed_rotation")
            .and_then(Value::as_array)
            .and_then(|a| {
                let v: Vec<f64> = a.iter().filter_map(Value::as_f64).collect();
                <[f64; 3]>::try_from(v).ok()
            })
            .filter(|v| v.iter().all(|c| c.is_finite()) && v.iter().any(|c| *c != 0.0));
        let (rotation, levelled) = match vector {
            Some(v) => (axis_angle(v), true),
            None => {
                let heading = image
                    .heading
                    .ok_or("Mapillary says neither its rotation nor its heading")?;
                (level(heading), false)
            }
        };
        Ok(Camera {
            model,
            focal,
            k1,
            k2,
            rotation,
            levelled,
        })
    }

    /// The compass heading the camera looks at, in degrees: of a
    /// panorama, its picture's middle.
    pub fn heading(&self) -> f64 {
        let forward = self.rotation[2];
        forward[0].atan2(forward[1]).to_degrees().rem_euclid(360.0)
    }

    /// Where the world direction `ray` lands on a `width` × `height`
    /// picture taken by the camera, in pixels from its top left corner
    /// (pixel `i` spans `i` to `i + 1`); `None` where it does not land on
    /// it.
    pub fn project(&self, ray: [f64; 3], width: u32, height: u32) -> Option<(f64, f64)> {
        let [x, y, z] = apply(&self.rotation, ray);
        let (w, h) = (f64::from(width), f64::from(height));
        if self.model == Model::Spherical {
            let lon = x.atan2(z);
            let lat = (-y).atan2(x.hypot(z));
            return Some((
                (lon / std::f64::consts::TAU + 0.5) * w,
                (0.5 - lat / std::f64::consts::PI) * h,
            ));
        }
        let (u, v) = match self.model {
            Model::Perspective => {
                if z <= 1e-9 {
                    return None;
                }
                let (xn, yn) = (x / z, y / z);
                let r2 = xn * xn + yn * yn;
                let d = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
                (self.focal * d * xn, self.focal * d * yn)
            }
            _ => {
                let r = x.hypot(y);
                let theta = r.atan2(z);
                if theta > 0.95 * std::f64::consts::PI {
                    return None;
                }
                let t2 = theta * theta;
                let td = theta * (1.0 + self.k1 * t2 + self.k2 * t2 * t2);
                if r < 1e-12 {
                    (0.0, 0.0)
                } else {
                    (self.focal * td * x / r, self.focal * td * y / r)
                }
            }
        };
        let size = w.max(h);
        let (px, py) = (w / 2.0 + u * size, h / 2.0 + v * size);
        (px >= 0.0 && px <= w && py >= 0.0 && py <= h).then_some((px, py))
    }

    /// The photo's pixels a radian at the middle of its picture, `width`
    /// pixels wide: what a view's own pixels are sized by.
    pub fn pixels_per_radian(&self, width: u32, height: u32) -> f64 {
        match self.model {
            Model::Spherical => f64::from(width) / std::f64::consts::TAU,
            _ => self.focal * f64::from(width.max(height)),
        }
    }
}

/// A level pinhole camera of our own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// The compass heading it looks at, degrees clockwise from true north.
    pub heading: f64,
    /// How far above the horizon it looks, in degrees.
    pub pitch: f64,
    /// Its horizontal field of view, in degrees.
    pub fov: f64,
    /// Its width, in pixels.
    pub width: u32,
    /// Its height, in pixels.
    pub height: u32,
}

impl View {
    /// The world direction of the ray through the point `(x, y)` of the
    /// view, in pixels from its top left corner.
    pub fn ray(&self, x: f64, y: f64) -> [f64; 3] {
        let (sh, ch) = self.heading.to_radians().sin_cos();
        let (sp, cp) = self.pitch.to_radians().sin_cos();
        let forward = [sh * cp, ch * cp, sp];
        let right = [ch, -sh, 0.0];
        let down = [sh * sp, ch * sp, -cp];
        let f = f64::from(self.width) / 2.0 / (self.fov.to_radians() / 2.0).tan();
        let u = (x - f64::from(self.width) / 2.0) / f;
        let v = (y - f64::from(self.height) / 2.0) / f;
        [0, 1, 2].map(|i| forward[i] + u * right[i] + v * down[i])
    }
}

/// The view's side, in pixels, at which a view `fov` degrees wide has the
/// photo's own resolution in its middle.
fn side(camera: &Camera, width: u32, height: u32, fov: f64) -> u32 {
    let side = 2.0 * camera.pixels_per_radian(width, height) * (fov.to_radians() / 2.0).tan();
    (side.round() as u32).clamp(16, 8192)
}

/// `count` views of a panorama, `fov` degrees wide and square, at headings
/// evenly round from north, `pitch` degrees above the horizon, each at the
/// panorama's own resolution.
pub fn panorama_views(
    camera: &Camera,
    width: u32,
    height: u32,
    count: usize,
    fov: f64,
    pitch: f64,
) -> Vec<View> {
    let side = side(camera, width, height, fov);
    (0..count)
        .map(|i| View {
            heading: 360.0 * i as f64 / count as f64,
            pitch,
            fov,
            width: side,
            height: side,
        })
        .collect()
}

/// The widest level view at the photo's own heading, of its picture's
/// shape, that the `width` × `height` picture covers whole; at its
/// resolution. `None` where not even a narrow one fits (a camera looking
/// at the sky or the ground).
pub fn fit_view(camera: &Camera, width: u32, height: u32) -> Option<View> {
    let heading = camera.heading();
    let aspect = f64::from(height) / f64::from(width);
    let fits = |fov: f64| {
        let view = View {
            heading,
            pitch: 0.0,
            fov,
            width: 1000,
            height: (1000.0 * aspect).round() as u32,
        };
        let (w, h) = (f64::from(view.width), f64::from(view.height));
        let steps = 48;
        (0..=steps).all(|i| {
            let t = i as f64 / steps as f64;
            [(t * w, 0.0), (t * w, h), (0.0, t * h), (w, t * h)]
                .into_iter()
                .all(|(x, y)| camera.project(view.ray(x, y), width, height).is_some())
        })
    };
    let (mut lo, mut hi) = (1.0, 179.0);
    if !fits(lo) {
        return None;
    }
    for _ in 0..40 {
        let mid = (lo + hi) / 2.0;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let width_px = side(camera, width, height, lo);
    Some(View {
        heading,
        pitch: 0.0,
        fov: lo,
        width: width_px,
        height: ((f64::from(width_px) * aspect).round() as u32).max(1),
    })
}

/// `view` drawn out of `picture`, taken by `camera`: each pixel the
/// picture's colour where its ray lands (bilinear), black where it lands
/// off it.
pub fn render(picture: &RgbImage, camera: &Camera, view: &View) -> RgbImage {
    let (w, h) = picture.dimensions();
    let wrap = camera.model == Model::Spherical;
    let at = |x: i64, y: i64| -> [f64; 3] {
        let x = if wrap {
            x.rem_euclid(i64::from(w))
        } else {
            x.clamp(0, i64::from(w) - 1)
        };
        let y = y.clamp(0, i64::from(h) - 1);
        picture.get_pixel(x as u32, y as u32).0.map(f64::from)
    };
    RgbImage::from_fn(view.width, view.height, |i, j| {
        let ray = view.ray(f64::from(i) + 0.5, f64::from(j) + 0.5);
        let Some((px, py)) = camera.project(ray, w, h) else {
            return Rgb([0, 0, 0]);
        };
        let (x, y) = (px - 0.5, py - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (a, b, c, d) = (
            at(x0, y0),
            at(x0 + 1, y0),
            at(x0, y0 + 1),
            at(x0 + 1, y0 + 1),
        );
        Rgb([0, 1, 2].map(|k| {
            let top = a[k] * (1.0 - fx) + b[k] * fx;
            let bottom = c[k] * (1.0 - fx) + d[k] * fx;
            (top * (1.0 - fy) + bottom * fy).round().clamp(0.0, 255.0) as u8
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn photo(fields: Value, heading: Option<f64>, is_pano: bool) -> Image {
        let Value::Object(fields) = fields else {
            panic!("fields are an object")
        };
        Image {
            id: "1".into(),
            captured_at: None,
            position: Some((11.0, 44.0)),
            position_computed: true,
            heading,
            heading_computed: true,
            is_pano,
            quality_score: None,
            sequence: None,
            creator: None,
            picture_url: None,
            fields,
        }
    }

    fn close(a: f64, b: f64, tolerance: f64) -> bool {
        (a - b).abs() <= tolerance
    }

    #[test]
    fn a_rotation_looks_where_mapillary_says_it_heads() {
        // A panorama of the download this was written on: Mapillary's own
        // computed_compass_angle is 10.201342011832.
        let camera = Camera::of(&photo(
            json!({"camera_type": "spherical", "computed_rotation": [1.723204, 0.251619, 0.476914]}),
            Some(10.201342011832),
            true,
        ))
        .unwrap();
        assert!(camera.levelled);
        assert!(
            close(camera.heading(), 10.201342011832, 1e-4),
            "{}",
            camera.heading()
        );
        // A rotation is a rotation.
        let r = camera.rotation;
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = (0..3).map(|k| r[i][k] * r[j][k]).sum();
                assert!(close(dot, f64::from(u8::from(i == j)), 1e-12));
            }
        }
        // None, or all zeros: the heading alone, level.
        let fallback = Camera::of(&photo(
            json!({"camera_type": "spherical", "computed_rotation": [0, 0, 0]}),
            Some(250.0),
            true,
        ))
        .unwrap();
        assert!(!fallback.levelled && close(fallback.heading(), 250.0, 1e-9));
    }

    #[test]
    fn what_is_not_said_is_not_guessed() {
        let no_lens = photo(json!({"camera_type": "perspective"}), Some(0.0), false);
        assert!(Camera::of(&no_lens).unwrap_err().contains("lens"));
        let no_kind = photo(json!({}), Some(0.0), false);
        assert!(Camera::of(&no_kind).is_err());
        let nothing = photo(json!({"camera_type": "spherical"}), None, true);
        assert!(Camera::of(&nothing).unwrap_err().contains("heading"));
        // A panorama with no type is spherical.
        let pano = photo(json!({}), Some(0.0), true);
        assert_eq!(Camera::of(&pano).unwrap().model, Model::Spherical);
    }

    #[test]
    fn a_level_panorama_has_north_in_its_middle_and_east_a_quarter_on() {
        let camera =
            Camera::of(&photo(json!({"camera_type": "spherical"}), Some(0.0), true)).unwrap();
        let at = |ray| camera.project(ray, 2048, 1024).unwrap();
        let (x, y) = at([0.0, 1.0, 0.0]);
        assert!(close(x, 1024.0, 1e-9) && close(y, 512.0, 1e-9));
        assert!(close(at([1.0, 0.0, 0.0]).0, 1536.0, 1e-9));
        assert!(close(at([-1.0, 0.0, 0.0]).0, 512.0, 1e-9));
        assert!(close(at([0.0, 0.0, 1.0]).1, 0.0, 1e-9), "up is the top");
        // Four views of 90° at the panorama's own resolution.
        let views = panorama_views(&camera, 2048, 1024, 4, 90.0, 0.0);
        let headings: Vec<f64> = views.iter().map(|v| v.heading).collect();
        assert_eq!(headings, [0.0, 90.0, 180.0, 270.0]);
        assert!(views.iter().all(|v| v.width == 652 && v.height == 652));
        // The middle of the east view is east.
        let (x, _) = at(views[1].ray(326.0, 326.0));
        assert!(close(x, 1536.0, 1e-6));
    }

    #[test]
    fn a_level_lens_without_distortion_is_fitted_whole() {
        let camera = Camera::of(&photo(
            json!({"camera_type": "perspective", "camera_parameters": [0.8, 0.0, 0.0]}),
            Some(30.0),
            false,
        ))
        .unwrap();
        // The middle ray lands in the middle.
        let (x, y) = camera
            .project(
                View {
                    heading: 30.0,
                    pitch: 0.0,
                    fov: 60.0,
                    width: 10,
                    height: 10,
                }
                .ray(5.0, 5.0),
                2000,
                1500,
            )
            .unwrap();
        assert!(close(x, 1000.0, 1e-9) && close(y, 750.0, 1e-9));
        // Behind it, nothing.
        assert!(camera.project([-0.5, -0.866, 0.0], 2000, 1500).is_none());
        let view = fit_view(&camera, 2000, 1500).unwrap();
        let whole = 2.0 * (0.5_f64 / 0.8).atan().to_degrees();
        assert!(close(view.fov, whole, 0.01), "{} against {whole}", view.fov);
        assert!(close(view.heading, 30.0, 1e-9));
        // At the photo's own size, give or take a pixel.
        assert!(view.width.abs_diff(2000) <= 1 && view.height.abs_diff(1500) <= 1);
    }

    #[test]
    fn a_leaning_camera_gives_a_narrower_level_view() {
        // Turned 10° about its forward axis (a roll).
        let mut camera = Camera::of(&photo(
            json!({"camera_type": "perspective", "camera_parameters": [0.8, 0.0, 0.0]}),
            Some(0.0),
            false,
        ))
        .unwrap();
        let upright = fit_view(&camera, 2000, 1500).unwrap();
        let (s, c) = 10f64.to_radians().sin_cos();
        let roll = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        let r = camera.rotation;
        camera.rotation =
            [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| roll[i][k] * r[k][j]).sum()));
        let leaning = fit_view(&camera, 2000, 1500).unwrap();
        assert!(
            leaning.fov < upright.fov - 3.0,
            "{} {}",
            leaning.fov,
            upright.fov
        );
        assert!(close(leaning.heading, 0.0, 1e-6));
    }

    #[test]
    fn distortion_and_fisheyes_project_from_the_middle_out() {
        let fisheye = Camera::of(&photo(
            json!({"camera_type": "fisheye", "camera_parameters": [0.3, 0.01, 0.0]}),
            Some(0.0),
            false,
        ))
        .unwrap();
        let (x, y) = fisheye.project([0.0, 1.0, 0.0], 1000, 1000).unwrap();
        assert!(close(x, 500.0, 1e-9) && close(y, 500.0, 1e-9));
        // 80° off the axis still lands on a fisheye's picture.
        let (s, c) = 80f64.to_radians().sin_cos();
        assert!(fisheye.project([s, c, 0.0], 1000, 1000).is_some());
        // Barrel distortion pulls a corner ray in.
        let plain = Camera::of(&photo(
            json!({"camera_type": "perspective", "camera_parameters": [0.8, 0.0, 0.0]}),
            Some(0.0),
            false,
        ))
        .unwrap();
        let barrel = Camera {
            k1: -0.1,
            ..plain.clone()
        };
        let ray = [0.3, 1.0, 0.2];
        let (xp, _) = plain.project(ray, 1000, 1000).unwrap();
        let (xb, _) = barrel.project(ray, 1000, 1000).unwrap();
        assert!(xb < xp && xb > 500.0);
    }

    #[test]
    fn a_view_is_drawn_from_the_picture() {
        // East half red, west half blue, of a level panorama looking north.
        let picture = RgbImage::from_fn(360, 180, |x, _| {
            if x >= 180 {
                Rgb([255, 0, 0])
            } else {
                Rgb([0, 0, 255])
            }
        });
        let camera =
            Camera::of(&photo(json!({"camera_type": "spherical"}), Some(0.0), true)).unwrap();
        let views = panorama_views(&camera, 360, 180, 4, 90.0, 0.0);
        let east = render(&picture, &camera, &views[1]);
        let west = render(&picture, &camera, &views[3]);
        assert_eq!(
            east.get_pixel(east.width() / 2, east.height() / 2).0,
            [255, 0, 0]
        );
        assert_eq!(
            west.get_pixel(west.width() / 2, west.height() / 2).0,
            [0, 0, 255]
        );
        // The north view straddles the seam: blue on its left, red on its right.
        let north = render(&picture, &camera, &views[0]);
        assert_eq!(north.get_pixel(2, north.height() / 2).0, [0, 0, 255]);
        assert_eq!(
            north.get_pixel(north.width() - 3, north.height() / 2).0,
            [255, 0, 0]
        );
    }
}
