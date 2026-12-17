//! OrMaI's overprint dataset, read from the folder its zip unpacks to.
//!
//! # The folder
//!
//! ```text
//! manifest.json       what the dataset is (only read for its dpi)
//! labels.csv          one map per line: see MapEntry
//! images/<key>.png    the map, RGB, transparency flattened onto white
//! courses.json        the course library, in mm of paper as printed
//! own/<key>.json      the courses run on that very map, in its pixels
//! ```
//!
//! Every map was answered by hand: `course` when any part of a course is
//! printed on it (circles, lines, numbers, or only the control description
//! table), `clean` when none is. The maps are split into train, val and test
//! by *group* — maps of the same ground share one — so the same terrain never
//! sits on both sides of a split.
//!
//! The images are brought to one paper resolution (150 dpi, about 5.9 pixels
//! per mm) where the paper size is known; [`MapEntry::px_per_mm`] is each
//! image's own, and is what a course is drawn at.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use image::RgbImage;
use serde::Deserialize;

use crate::course::{Control, Kind};

/// The table of maps.
pub const LABELS_FILE: &str = "labels.csv";

/// The course library.
pub const COURSES_FILE: &str = "courses.json";

/// What the dataset is.
pub const MANIFEST_FILE: &str = "manifest.json";

/// The folder of map images.
pub const IMAGES_DIR: &str = "images";

/// The folder of each map's own courses.
pub const OWN_DIR: &str = "own";

/// What went wrong reading the dataset.
#[derive(Debug)]
pub struct DataError(pub String);

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DataError {}

fn error(what: impl Into<String>) -> DataError {
    DataError(what.into())
}

/// What a person answered about a map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Answer {
    /// Some part of a course is printed on it.
    Course,
    /// None is.
    Clean,
}

impl Answer {
    /// The word `labels.csv` uses.
    pub fn as_str(self) -> &'static str {
        match self {
            Answer::Course => "course",
            Answer::Clean => "clean",
        }
    }
}

/// Which part of the dataset a map is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Split {
    /// Trained on.
    Train,
    /// Watched while training, and the threshold chosen on.
    Val,
    /// Scored once, at the end.
    Test,
}

impl Split {
    /// Every split, in order.
    pub const ALL: [Split; 3] = [Split::Train, Split::Val, Split::Test];

    /// The word `labels.csv` uses.
    pub fn as_str(self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Val => "val",
            Split::Test => "test",
        }
    }

    /// The split a word names.
    pub fn parse(word: &str) -> Option<Split> {
        Split::ALL.into_iter().find(|s| s.as_str() == word)
    }
}

/// How an image was brought to the dataset's resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resize {
    /// Brought to the dataset's dpi from the paper size.
    Paper,
    /// Kept as it was: already at or below the dpi, or small.
    None,
    /// The paper size is unknown: the long side was cut to a fixed length.
    LongSide,
}

/// One line of `labels.csv`: a map, and what was answered about it.
#[derive(Clone, Debug)]
pub struct MapEntry {
    /// OrMaI's id of the map, and its image's file name.
    pub key: String,
    /// What was answered.
    pub answer: Answer,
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
    /// Pixels per metre of ground in the original image, where known.
    pub px_per_m: Option<f64>,
    /// The original image's size.
    pub orig_width: u32,
    /// The original image's size.
    pub orig_height: u32,
    /// The size of `images/<key>.png`.
    pub width: u32,
    /// The size of `images/<key>.png`.
    pub height: u32,
    /// Pixels per mm of paper in `images/<key>.png`, where known.
    pub px_per_mm: Option<f64>,
    /// How the image was resized.
    pub resize: Resize,
    /// How many courses `own/<key>.json` holds.
    pub own_courses: usize,
}

/// A course: its controls in running order, and what it is.
#[derive(Clone, Debug)]
pub struct Course {
    /// Livelox's class, `<year>/<event>/<class>`.
    pub class: String,
    /// The class's name as printed, where known.
    pub name: String,
    /// The scale of the map it was printed on, for a library course.
    pub scale: Option<u32>,
    /// The controls, in running order: in mm of paper (x east, y south,
    /// around the course's middle) for a library course, in the image's
    /// pixels for a map's own. A control's label is its code.
    pub controls: Vec<Control>,
}

#[derive(Deserialize)]
struct RawControl {
    x: f64,
    y: f64,
    kind: String,
    #[serde(default)]
    code: String,
}

#[derive(Deserialize)]
struct RawCourse {
    #[serde(default)]
    class: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    scale: Option<u32>,
    controls: Vec<RawControl>,
}

#[derive(Deserialize)]
struct RawOwn {
    courses: Vec<RawCourse>,
}

#[derive(Deserialize)]
struct RawManifest {
    #[serde(default)]
    dpi: Option<f64>,
}

impl RawCourse {
    fn into_course(self) -> Result<Course, DataError> {
        let controls = self
            .controls
            .into_iter()
            .map(|c| {
                let kind = match c.kind.as_str() {
                    "start" => Kind::Start,
                    "control" => Kind::Control,
                    "finish" => Kind::Finish,
                    other => return Err(error(format!("a control of kind \"{other}\""))),
                };
                Ok(Control::new(c.x, c.y, kind, &c.code))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Course {
            class: self.class,
            name: self.name.unwrap_or_default(),
            scale: self.scale,
            controls,
        })
    }
}

/// The dataset: its maps and its course library. The images and the maps'
/// own courses are read when asked for.
#[derive(Clone, Debug)]
pub struct OverprintDataset {
    root: PathBuf,
    /// Every map, in `labels.csv`'s order.
    pub maps: Vec<MapEntry>,
    /// The course library.
    pub library: Vec<Course>,
    /// The resolution the images were brought to, in dots per inch.
    pub dpi: f64,
}

impl OverprintDataset {
    /// Reads the folder: `labels.csv`, `courses.json` and the manifest's dpi
    /// (150 where there is no manifest).
    pub fn open(root: &Path) -> Result<OverprintDataset, DataError> {
        let read = |name: &str| {
            std::fs::read_to_string(root.join(name))
                .map_err(|e| error(format!("{}: {e}", root.join(name).display())))
        };
        let maps = parse_labels(&read(LABELS_FILE)?)?;
        let library: Vec<RawCourse> = serde_json::from_str(&read(COURSES_FILE)?)
            .map_err(|e| error(format!("{COURSES_FILE}: {e}")))?;
        let library = library
            .into_iter()
            .map(RawCourse::into_course)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| error(format!("{COURSES_FILE}: {e}")))?;
        let dpi = match read(MANIFEST_FILE) {
            Ok(text) => serde_json::from_str::<RawManifest>(&text)
                .map_err(|e| error(format!("{MANIFEST_FILE}: {e}")))?
                .dpi
                .unwrap_or(150.0),
            Err(_) => 150.0,
        };
        Ok(OverprintDataset {
            root: root.to_path_buf(),
            maps,
            library,
            dpi,
        })
    }

    /// A dataset of nothing, rooted nowhere: for tests to fill in.
    pub fn empty() -> OverprintDataset {
        OverprintDataset {
            root: PathBuf::new(),
            maps: Vec::new(),
            library: Vec::new(),
            dpi: 150.0,
        }
    }

    /// The folder it was read from.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The file of a map's image.
    pub fn image_path(&self, map: &MapEntry) -> PathBuf {
        self.root.join(IMAGES_DIR).join(format!("{}.png", map.key))
    }

    /// A map's image, as RGB.
    pub fn image(&self, map: &MapEntry) -> Result<RgbImage, DataError> {
        let path = self.image_path(map);
        image::open(&path)
            .map(|i| i.into_rgb8())
            .map_err(|e| error(format!("{}: {e}", path.display())))
    }

    /// The courses run on a map, in its image's pixels; none where it has no
    /// `own/<key>.json`.
    pub fn own_courses(&self, map: &MapEntry) -> Result<Vec<Course>, DataError> {
        if map.own_courses == 0 {
            return Ok(Vec::new());
        }
        let path = self.root.join(OWN_DIR).join(format!("{}.json", map.key));
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(error(format!("{}: {e}", path.display()))),
        };
        let own: RawOwn =
            serde_json::from_str(&text).map_err(|e| error(format!("{}: {e}", path.display())))?;
        own.courses
            .into_iter()
            .map(RawCourse::into_course)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| error(format!("{}: {e}", path.display())))
    }

    /// The maps of one split.
    pub fn split(&self, split: Split) -> impl Iterator<Item = &MapEntry> {
        self.maps.iter().filter(move |m| m.split == split)
    }

    /// How many maps of each split got each answer.
    pub fn counts(&self) -> BTreeMap<(Split, Answer), usize> {
        let mut counts = BTreeMap::new();
        for map in &self.maps {
            *counts.entry((map.split, map.answer)).or_insert(0) += 1;
        }
        counts
    }

    /// The map with this key.
    pub fn map(&self, key: &str) -> Option<&MapEntry> {
        self.maps.iter().find(|m| m.key == key)
    }
}

/// Splits one line of CSV into its fields: commas, and double quotes around
/// a field holding one (a doubled quote inside is a quote).
fn csv_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => fields.push(std::mem::take(&mut field)),
            _ => field.push(c),
        }
    }
    fields.push(field);
    fields
}

/// Reads `labels.csv`: a header naming the columns, then one map per line.
pub fn parse_labels(text: &str) -> Result<Vec<MapEntry>, DataError> {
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
        "px_per_m",
        "orig_width",
        "orig_height",
        "width",
        "height",
        "px_per_mm",
        "resize",
        "own_courses",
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
            "course" => Answer::Course,
            "clean" => Answer::Clean,
            other => return Err(line_error(format!("answer \"{other}\""))),
        };
        let split = Split::parse(get(2)?)
            .ok_or_else(|| line_error(format!("split \"{}\"", get(2).unwrap_or(""))))?;
        let resize = match get(14)? {
            "paper" => Resize::Paper,
            "none" | "" => Resize::None,
            "long_side" => Resize::LongSide,
            other => return Err(line_error(format!("resize \"{other}\""))),
        };
        let px_per_mm: Option<f64> = optional(get(13)?).map_err(&line_error)?;
        maps.push(MapEntry {
            key: get(0)?.to_string(),
            answer,
            split,
            group: get(3)?.to_string(),
            sha256: get(4)?.to_string(),
            livelox_id: optional(get(5)?).map_err(&line_error)?,
            dir: get(6)?.to_string(),
            scale: optional(get(7)?).map_err(&line_error)?,
            px_per_m: optional(get(8)?).map_err(&line_error)?,
            orig_width: required(9)?,
            orig_height: required(10)?,
            width: required(11)?,
            height: required(12)?,
            px_per_mm: px_per_mm.filter(|v| *v > 0.0),
            resize,
            own_courses: optional(get(15)?).map_err(&line_error)?.unwrap_or(0),
        });
        if maps.last().is_some_and(|m| m.key.is_empty()) {
            return Err(line_error("an empty key".to_string()));
        }
    }
    Ok(maps)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LABELS: &str = "\
key,answer,split,group,sha256,livelox_id,dir,scale,px_per_m,orig_width,orig_height,width,height,px_per_mm,resize,own_courses
19341652466848,clean,train,19341652466848,e4,5878,Haarup Sande_5878,10000,1.1722,3286,2275,1655,1146,5.9040,paper,2
78935542388551,course,test,7,3d,182401,\"CLC, Etappe 2_C2_182401\",7500,1.5861,3510,2550,1743,1266,5.9071,paper,1
5,clean,val,5,ab,,x,,,100,80,100,80,,long_side,0
";

    #[test]
    fn labels_are_read_quotes_and_empty_fields_included() {
        let maps = parse_labels(LABELS).unwrap();
        assert_eq!(maps.len(), 3);
        assert_eq!(maps[0].answer, Answer::Clean);
        assert_eq!(maps[0].split, Split::Train);
        assert_eq!(maps[0].own_courses, 2);
        assert_eq!(maps[1].dir, "CLC, Etappe 2_C2_182401");
        assert_eq!(maps[1].answer, Answer::Course);
        assert_eq!(maps[1].scale, Some(7500));
        assert_eq!(maps[1].px_per_mm, Some(5.9071));
        assert_eq!(maps[2].px_per_mm, None);
        assert_eq!(maps[2].livelox_id, None);
        assert_eq!(maps[2].resize, Resize::LongSide);
        assert_eq!(maps[2].split, Split::Val);
    }

    #[test]
    fn a_bad_answer_names_its_line() {
        let bad = LABELS.replace("course,test", "maybe,test");
        let e = parse_labels(&bad).unwrap_err();
        assert!(e.0.contains("line 3"), "{e}");
    }

    #[test]
    fn csv_fields_handle_doubled_quotes() {
        assert_eq!(
            csv_fields("a,\"b \"\"c\"\", d\",e"),
            ["a", "b \"c\", d", "e"]
        );
    }

    #[test]
    fn courses_are_read_with_their_kinds() {
        let raw: Vec<RawCourse> = serde_json::from_str(
            r#"[{"id":0,"class":"c","name":"H21","scale":10000,
                 "controls":[{"x":1,"y":2,"kind":"start","code":"S1"},
                             {"x":3,"y":4,"kind":"control","code":"31"},
                             {"x":5,"y":6,"kind":"finish","code":"F1"}]}]"#,
        )
        .unwrap();
        let course = raw.into_iter().next().unwrap().into_course().unwrap();
        assert_eq!(course.controls.len(), 3);
        assert_eq!(course.controls[0].kind, Kind::Start);
        assert_eq!(course.controls[1].label, "31");
        assert_eq!(course.controls[2].kind, Kind::Finish);
        assert_eq!(course.scale, Some(10000));
    }
}
