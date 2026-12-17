//! A clean map with a course drawn onto it: the positives the dataset has
//! too few of.
//!
//! The course is the map's own where it has one (`own/<key>.json`, a course
//! really run on that ground, placed through the map's georeference) three
//! times in four, and otherwise one of the library's, put somewhere at random
//! ([`crate::overprint::place`]). Either way it is drawn in a new
//! [`Look`]. A map whose paper resolution is unknown is taken to be at 4 to 6
//! pixels per mm, which is where most scanned maps are.

use image::RgbImage;
use serde::Serialize;

use super::data::{DataError, MapEntry, OverprintDataset};
use crate::overprint::{draw_named, place, Drawn, Look};
use crate::random::Random;

/// How often a map's own course is drawn, where it has one.
pub const OWN_COURSE_CHANCE: f64 = 0.75;

/// The paper resolution assumed for a map whose own is unknown, in pixels
/// per mm.
pub const UNKNOWN_PX_PER_MM: (f64, f64) = (4.0, 6.0);

/// Which course was drawn.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "from", rename_all = "lowercase")]
pub enum CourseSource {
    /// The map's own, the `index`-th of `own/<key>.json`.
    Own {
        /// Which of the map's own courses.
        index: usize,
        /// Its Livelox class.
        class: String,
    },
    /// The library's `index`-th.
    Library {
        /// Which of the library's courses.
        index: usize,
        /// Its Livelox class.
        class: String,
    },
}

/// Where the course is to come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CourseChoice {
    /// The map's own [`OWN_COURSE_CHANCE`] of the time where it has one, the
    /// library's otherwise.
    #[default]
    Any,
    /// The map's own, always: an error for a map without one.
    Own,
    /// The library's, always.
    Library,
}

/// A course drawn onto a map, and how.
pub struct Synthetic {
    /// The map with its course, and the mask of what was drawn.
    pub drawn: Drawn,
    /// Which course.
    pub source: CourseSource,
    /// In which look.
    pub look: Look,
    /// At how many pixels per mm.
    pub px_per_mm: f64,
}

/// Draws a course onto `image`, `map`'s picture, from where `choice` says.
pub fn synthesize(
    dataset: &OverprintDataset,
    map: &MapEntry,
    image: &RgbImage,
    choice: CourseChoice,
    random: &mut Random,
) -> Result<Synthetic, DataError> {
    let px_per_mm = map
        .px_per_mm
        .unwrap_or_else(|| random.between(UNKNOWN_PX_PER_MM.0, UNKNOWN_PX_PER_MM.1));
    let own = match choice {
        CourseChoice::Library => Vec::new(),
        _ => dataset.own_courses(map)?,
    };
    if choice == CourseChoice::Own && own.is_empty() {
        return Err(DataError(format!(
            "map {} has no course of its own",
            map.key
        )));
    }
    let take_own = match choice {
        CourseChoice::Own => true,
        CourseChoice::Library => false,
        CourseChoice::Any => !own.is_empty() && random.chance(OWN_COURSE_CHANCE),
    };
    let (controls, name, source) = if take_own {
        let index = random.below(own.len());
        let course = &own[index];
        (
            course.controls.clone(),
            course.name.clone(),
            CourseSource::Own {
                index,
                class: course.class.clone(),
            },
        )
    } else {
        if dataset.library.is_empty() {
            return Err(DataError("the course library is empty".to_string()));
        }
        let index = random.below(dataset.library.len());
        let course = &dataset.library[index];
        let (width, height) = image.dimensions();
        (
            place(&course.controls, width, height, px_per_mm, random),
            course.name.clone(),
            CourseSource::Library {
                index,
                class: course.class.clone(),
            },
        )
    };
    let look = Look::random(random);
    let drawn = draw_named(image, &controls, &name, px_per_mm, &look, random);
    Ok(Synthetic {
        drawn,
        source,
        look,
        px_per_mm,
    })
}
