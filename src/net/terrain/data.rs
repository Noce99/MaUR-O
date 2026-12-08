//! OrMaI's terrain mask dataset, read from the folder its zip unpacks to.
//!
//! # The folder
//!
//! ```text
//! manifest.json       what the dataset is (only read for its dpi)
//! labels.csv          one map per line: see TerrainMap
//! images/<key>.png    the map, RGB, transparency flattened onto white
//! masks/<key>.png     its mask, 8-bit grey at the image's size: 255 terrain, 0 not
//! shapes/<key>.json   the mask as it was drawn, polygons in the image's pixels
//! ```
//!
//! Every mask was drawn by hand on OrMaI's `/label/mask`. *Terrain* is all
//! that the map draws of the ground (white forest, north lines and a printed
//! course included), and whatever is printed straight onto it, the map
//! showing around it; not terrain are the paper's margins, titles, legends,
//! logos, north arrows and the control description table where they have a
//! background of their own, any box printed over the map, and whatever lies
//! around the sheet. The maps keep the split they
//! had in the overprint dataset ([`crate::net::overprint::data`]); the test
//! maps are the fixed test set of masks, never trained on.
//!
//! The images are the overprint dataset's, at one paper resolution (150 dpi,
//! about 5.9 pixels per mm) where the paper size is known;
//! [`TerrainMap::px_per_mm`] is each image's own.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use image::{GrayImage, RgbImage};
use serde::Deserialize;

use crate::bus::csv_fields;
use crate::net::overprint::data::{Answer, DataError, Resize, Split};

/// The table of maps.
pub const LABELS_FILE: &str = "labels.csv";

/// What the dataset is.
pub const MANIFEST_FILE: &str = "manifest.json";

/// The folder of map images.
pub const IMAGES_DIR: &str = "images";

/// The folder of masks.
pub const MASKS_DIR: &str = "masks";

fn error(what: impl Into<String>) -> DataError {
    DataError(what.into())
}

/// One line of `labels.csv`: a map with a mask.
#[derive(Clone, Debug)]
pub struct TerrainMap {
    /// OrMaI's id of the map, and its files' name.
    pub key: String,
    /// Whether a course is printed on it, where step 1 answered.
    pub answer: Option<Answer>,
    /// Which split it is in.
    pub split: Split,
    /// The maps of the same ground share it.
    pub group: String,
    /// Of the original image.
    pub sha256: String,
    /// Livelox's id of the event, where known.
    pub livelox_id: Option<u64>,
    /// The folder the map came from.
    pub dir: String,
    /// The map's scale (10000 for 1:10 000), where known.
    pub scale: Option<u32>,
    /// The original image's size.
    pub orig_width: u32,
    /// The original image's size.
    pub orig_height: u32,
    /// The size of `images/<key>.png` and `masks/<key>.png`.
    pub width: u32,
    /// The size of `images/<key>.png` and `masks/<key>.png`.
    pub height: u32,
    /// Pixels per mm of paper in `images/<key>.png`, where known.
    pub px_per_mm: Option<f64>,
    /// How the image was resized.
    pub resize: Resize,
    /// The mask's share of terrain, 0 to 1.
    pub terrain: f64,
    /// How long the mask took to draw, in milliseconds, where known.
    pub ms: Option<u64>,
}

#[derive(Deserialize)]
struct RawManifest {
    #[serde(default)]
    dpi: Option<f64>,
}

/// The dataset: its maps. The images and masks are read when asked for.
#[derive(Clone, Debug)]
pub struct TerrainDataset {
    root: PathBuf,
    /// Every map, in `labels.csv`'s order.
    pub maps: Vec<TerrainMap>,
    /// The resolution the images were brought to, in dots per inch.
    pub dpi: f64,
}

impl TerrainDataset {
    /// Reads the folder: `labels.csv` and the manifest's dpi (150 where there
    /// is no manifest).
    pub fn open(root: &Path) -> Result<TerrainDataset, DataError> {
        let read = |name: &str| {
            std::fs::read_to_string(root.join(name))
                .map_err(|e| error(format!("{}: {e}", root.join(name).display())))
        };
        let maps = parse_labels(&read(LABELS_FILE)?)?;
        let dpi = match read(MANIFEST_FILE) {
            Ok(text) => serde_json::from_str::<RawManifest>(&text)
                .map_err(|e| error(format!("{MANIFEST_FILE}: {e}")))?
                .dpi
                .unwrap_or(150.0),
            Err(_) => 150.0,
        };
        Ok(TerrainDataset {
            root: root.to_path_buf(),
            maps,
            dpi,
        })
    }

    /// The folder it was read from.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// A map's image, as RGB.
    pub fn image(&self, map: &TerrainMap) -> Result<RgbImage, DataError> {
        let path = self.root.join(IMAGES_DIR).join(format!("{}.png", map.key));
        image::open(&path)
            .map(|i| i.into_rgb8())
            .map_err(|e| error(format!("{}: {e}", path.display())))
    }

    /// A map's mask: 255 where there is terrain, 0 where there is none, the
    /// image's size.
    pub fn mask(&self, map: &TerrainMap) -> Result<GrayImage, DataError> {
        let path = self.root.join(MASKS_DIR).join(format!("{}.png", map.key));
        let mask = image::open(&path)
            .map(|i| i.into_luma8())
            .map_err(|e| error(format!("{}: {e}", path.display())))?;
        if mask.dimensions() != (map.width, map.height) {
            return Err(error(format!(
                "{}: {}×{}, its image {}×{}",
                path.display(),
                mask.width(),
                mask.height(),
                map.width,
                map.height
            )));
        }
        Ok(mask)
    }

    /// The maps of one split.
    pub fn split(&self, split: Split) -> impl Iterator<Item = &TerrainMap> {
        self.maps.iter().filter(move |m| m.split == split)
    }

    /// How many maps each split has.
    pub fn counts(&self) -> BTreeMap<Split, usize> {
        let mut counts = BTreeMap::new();
        for map in &self.maps {
            *counts.entry(map.split).or_insert(0) += 1;
        }
        counts
    }

    /// The map with this key.
    pub fn map(&self, key: &str) -> Option<&TerrainMap> {
        self.maps.iter().find(|m| m.key == key)
    }
}

/// Reads `labels.csv`: a header naming the columns, then one map per line.
pub fn parse_labels(text: &str) -> Result<Vec<TerrainMap>, DataError> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = csv_fields(lines.next().ok_or_else(|| error("labels.csv is empty"))?);
    let column = |name: &str| {
        header
            .iter()
            .position(|h| h.trim() == name)
            .ok_or_else(|| error(format!("labels.csv has no column \"{name}\"")))
    };
    let names = [
        "key",
        "answer",
        "split",
        "group",
        "sha256",
        "livelox_id",
        "dir",
        "scale",
        "orig_width",
        "orig_height",
        "width",
        "height",
        "px_per_mm",
        "resize",
        "terrain",
        "ms",
    ];
    let at: Vec<usize> = names.iter().map(|n| column(n)).collect::<Result<_, _>>()?;

    let mut maps = Vec::new();
    for (number, line) in lines.enumerate() {
        let fields = csv_fields(line);
        let line_error = |what: String| error(format!("labels.csv line {}: {what}", number + 2));
        let get = |i: usize| -> Result<&str, DataError> {
            fields
                .get(at[i])
                .map(|f| f.trim())
                .ok_or_else(|| line_error(format!("no \"{}\"", names[i])))
        };
        fn optional<T: std::str::FromStr>(text: &str) -> Result<Option<T>, String> {
            if text.is_empty() {
                Ok(None)
            } else {
                text.parse()
                    .map(Some)
                    .map_err(|_| format!("\"{text}\" is not a number"))
            }
        }
        let required = |i: usize| -> Result<u32, DataError> {
            let text = get(i)?;
            text.parse()
                .map_err(|_| line_error(format!("{} \"{text}\" is not a number", names[i])))
        };
        let answer = match get(1)? {
            "course" => Some(Answer::Course),
            "clean" => Some(Answer::Clean),
            "" => None,
            other => return Err(line_error(format!("answer \"{other}\""))),
        };
        let split = Split::parse(get(2)?)
            .ok_or_else(|| line_error(format!("split \"{}\"", get(2).unwrap_or(""))))?;
        let resize = match get(13)? {
            "paper" => Resize::Paper,
            "none" | "" => Resize::None,
            "long_side" => Resize::LongSide,
            other => return Err(line_error(format!("resize \"{other}\""))),
        };
        let px_per_mm: Option<f64> = optional(get(12)?).map_err(line_error)?;
        let terrain: Option<f64> = optional(get(14)?).map_err(line_error)?;
        let map = TerrainMap {
            key: get(0)?.to_string(),
            answer,
            split,
            group: get(3)?.to_string(),
            sha256: get(4)?.to_string(),
            livelox_id: optional(get(5)?).map_err(line_error)?,
            dir: get(6)?.to_string(),
            scale: optional(get(7)?).map_err(line_error)?,
            orig_width: required(8)?,
            orig_height: required(9)?,
            width: required(10)?,
            height: required(11)?,
            px_per_mm: px_per_mm.filter(|v| *v > 0.0),
            resize,
            terrain: terrain.unwrap_or(0.0),
            ms: optional(get(15)?).map_err(line_error)?,
        };
        if map.key.is_empty() {
            return Err(line_error("an empty key".to_string()));
        }
        maps.push(map);
    }
    Ok(maps)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LABELS: &str = "\
key,answer,split,group,sha256,livelox_id,dir,scale,px_per_m,orig_width,orig_height,width,height,px_per_mm,resize,terrain,ms
798803096187131,course,test,798803096187131,96,101258,Gul_101258,15000,0.7893,1064,857,531,427,5.9085,paper,0.7017,73878
2,clean,train,2,ab,,\"A, b\",,,100,80,100,80,,long_side,1.0000,
3,,val,2,cd,7,c,4000,2.5,100,80,100,80,5.9,none,0.5,10
";

    #[test]
    fn labels_are_read_quotes_and_empty_fields_included() {
        let maps = parse_labels(LABELS).unwrap();
        assert_eq!(maps.len(), 3);
        assert_eq!(maps[0].answer, Some(Answer::Course));
        assert_eq!(maps[0].split, Split::Test);
        assert_eq!((maps[0].width, maps[0].height), (531, 427));
        assert_eq!(maps[0].px_per_mm, Some(5.9085));
        assert!((maps[0].terrain - 0.7017).abs() < 1e-9);
        assert_eq!(maps[0].ms, Some(73878));
        assert_eq!(maps[1].dir, "A, b");
        assert_eq!(maps[1].px_per_mm, None);
        assert_eq!(maps[1].resize, Resize::LongSide);
        assert_eq!(maps[1].ms, None);
        assert_eq!(maps[2].answer, None);
        assert_eq!(maps[2].split, Split::Val);
    }

    #[test]
    fn a_bad_split_names_its_line() {
        let bad = LABELS.replace("clean,train", "clean,trian");
        let e = parse_labels(&bad).unwrap_err();
        assert!(e.0.contains("line 3"), "{e}");
    }
}
