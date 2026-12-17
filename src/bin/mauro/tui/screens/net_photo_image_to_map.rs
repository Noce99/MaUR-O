//! `mauro net photo image-to-map`'s screen: a photo run, an aerial photo,
//! and where the simplified map read off it goes. Beside the form, what the
//! run picked reads photos into: its classes, and the ground a pixel was.

use ratatui::style::Stylize;
use ratatui::text::Line;

use maur_o::net::photo::data::{PhotoClasses, CLASSES_FILE};
use maur_o::net::photo::training::PhotoTrainingConfig;

use super::pair;
use crate::tui::form::{Field, Form, Tool, CHOICE_NOTE};
use crate::tui::gpu::{Probe, Snapshot};
use crate::tui::widgets::Pick;

const RUN: usize = 0;
const PHOTO: usize = 1;
const MAP_FILE: usize = 2;
const GPU: usize = 3;
const WEIGHTS: usize = 4;
const PIXEL_SIZE: usize = 5;
const SCALE: usize = 6;
const TILE: usize = 7;
const OVERLAP: usize = 8;
const TOLERANCE: usize = 9;
const CLASSES_IMAGE: usize = 10;
const OSM: usize = 11;
const OSM_DOWNLOAD: usize = 12;
const OSM_SAVE: usize = 13;
const OVERPASS_URL: usize = 14;
const OSM_GRID: usize = 15;
const NO_PHOTO: usize = 16;
const OSM_IMAGE: usize = 17;

/// What a photo run folder says about itself, without loading its weights.
#[derive(Clone, Debug, PartialEq)]
struct RunLook {
    backbone: String,
    classes: PhotoClasses,
    ground_resolution: Option<f64>,
    best: bool,
    /// Whether the network reads OpenStreetMap beside the photo.
    osm: bool,
}

impl RunLook {
    /// Reads `run`'s training.json and classes.json, or says what is wrong.
    fn of(run: &std::path::Path) -> Result<RunLook, String> {
        let text = std::fs::read_to_string(run.join("training.json"))
            .map_err(|_| "No training.json: not a run folder.".to_string())?;
        let config = PhotoTrainingConfig::from_json(&text)
            .map_err(|_| "Not a run of the photo network (net photo train).".to_string())?;
        let classes_file = run.join(CLASSES_FILE);
        let classes = if classes_file.is_file() {
            PhotoClasses::read(&classes_file)?
        } else {
            PhotoClasses::numbered(config.classes)
        };
        Ok(RunLook {
            backbone: config.backbone.name().to_string(),
            classes,
            ground_resolution: config.ground_resolution,
            best: run.join("best.bpk").is_file(),
            osm: config.osm,
        })
    }
}

pub struct NetPhotoImageToMap {
    form: Form,
    probe: Probe,
    gpus: Snapshot,
    look: Option<RunLook>,
}

impl NetPhotoImageToMap {
    pub fn new() -> Self {
        Self::with(Probe::start(), crate::net_train::ON_GPU)
    }

    fn with(probe: Probe, on_gpu: bool) -> Self {
        let mut form = Form::new(
            &["net", "photo", "image-to-map"],
            "Read",
            vec![
                Field::path("Run folder", Pick::Folder).arg("run"),
                Field::path(
                    "Photo",
                    Pick::Files(&["jpg", "jpeg", "png", "tif", "tiff", "bmp"]),
                )
                .arg("photo"),
                Field::text("Map").arg("map_file"),
                Field::choice("GPU", &["0"]).arg("gpu"),
                Field::path("Weights", Pick::AnyFile).arg("weights"),
                Field::text("Pixel size").arg("pixel_size").unit("m"),
                Field::text("Scale").arg("scale").unit("1:"),
                Field::text("Tile").arg("tile").unit("px"),
                Field::text("Overlap").arg("overlap").unit("px"),
                Field::text("Tolerance").arg("tolerance").unit("px"),
                Field::text("Classes image").arg("classes_image"),
                Field::path("OSM file", Pick::Files(&["osm"])).arg("osm"),
                Field::toggle("Download OSM").arg("osm_download"),
                Field::text("Save OSM").arg("osm_save"),
                Field::text("Overpass URL").arg("overpass_url"),
                Field::path("OSM grid", Pick::Files(&["png"])).arg("osm_grid"),
                Field::toggle("No photo").arg("no_photo"),
                Field::text("OSM image").arg("osm_image"),
            ],
        );
        let default_gpu = form.default(GPU).unwrap_or("0").to_string();
        form.set_choices(GPU, vec![default_gpu]);
        form.show(GPU, on_gpu);
        form.open_picker(RUN);
        let mut screen = Self {
            form,
            probe,
            gpus: Snapshot::default(),
            look: None,
        };
        screen.show_osm();
        screen.tick();
        screen
    }

    /// Looks at the run picked, and marks it red where it is not a photo
    /// run.
    fn read_run(&mut self) {
        let run = self.form.given(RUN).map(std::path::PathBuf::from);
        let (look, problem) = match run.as_deref().map(RunLook::of) {
            None => (None, None),
            Some(Ok(look)) => (Some(look), None),
            Some(Err(e)) => (None, Some(e)),
        };
        self.look = look;
        self.form.set_problem(RUN, problem);
        self.show_osm();
    }

    /// The OpenStreetMap fields, for a run that reads it (or one not yet
    /// picked); the download's own while downloading.
    fn show_osm(&mut self) {
        let reads = self.look.as_ref().is_none_or(|look| look.osm);
        for field in [OSM, OSM_DOWNLOAD, OSM_GRID, NO_PHOTO, OSM_IMAGE] {
            self.form.show(field, reads);
        }
        let downloading = reads && self.form.on(OSM_DOWNLOAD);
        self.form.show(OSM_SAVE, downloading);
        self.form.show(OVERPASS_URL, downloading);
    }
}

impl Tool for NetPhotoImageToMap {
    fn form(&self) -> &Form {
        &self.form
    }

    fn form_mut(&mut self) -> &mut Form {
        &mut self.form
    }

    fn explain(&self) -> fn(i32) -> Option<&'static str> {
        crate::net_photo_image_to_map::exit_meaning
    }

    fn changed(&mut self, field: usize) {
        if field == RUN {
            self.read_run();
        }
        if field == OSM_DOWNLOAD {
            self.show_osm();
        }
    }

    fn tick(&mut self) {
        let snapshot = self.probe.snapshot();
        if snapshot != self.gpus {
            self.gpus = snapshot;
            if self.gpus.available && !self.gpus.gpus.is_empty() {
                let choices = self
                    .gpus
                    .gpus
                    .iter()
                    .map(|g| format!("{}{CHOICE_NOTE}{}", g.index, g.name))
                    .collect();
                self.form.set_choices(GPU, choices);
            }
        }
    }

    fn panel(&self) -> Option<(&'static str, Vec<Line<'static>>)> {
        let look = self.look.as_ref()?;
        let mut lines = vec![
            pair("Encoder", look.backbone.clone()),
            pair(
                "Pixel",
                match look.ground_resolution {
                    Some(size) => format!("{size:.3} m, as trained"),
                    None => "not recorded: give Pixel size".to_string(),
                },
            ),
        ];
        lines.push(pair(
            "OSM",
            if !look.osm {
                "not read: photo only".to_string()
            } else if look.classes.draws_osm() {
                "read beside the photo".to_string()
            } else {
                "read, but classes.json has no OSM rules: OSM grid only".to_string()
            },
        ));
        if !look.best {
            lines.push(pair("Weights", "no best.bpk yet".to_string()).yellow());
        }
        lines.push(Line::from(""));
        for (index, name) in look.classes.names.iter().enumerate() {
            lines.push(pair(&format!("  {index}"), name.clone()));
        }
        Some(("Run", lines))
    }

    fn args(&self) -> Result<Vec<String>, String> {
        let form = &self.form;
        let mut args = ["net", "photo", "image-to-map"].map(String::from).to_vec();
        args.push(
            form.given(RUN)
                .ok_or("Pick the run folder (Enter on Run folder).")?
                .to_string(),
        );
        args.push(
            form.given(PHOTO)
                .ok_or("Pick the photo (Enter on Photo).")?
                .to_string(),
        );
        if let Some(map_file) = form.given(MAP_FILE).filter(|_| !form.is_default(MAP_FILE)) {
            args.push(map_file.to_string());
        }
        let gpu = form.choice_value(GPU);
        if form.shown(GPU) && Some(gpu) != form.default(GPU) {
            args.extend(["--gpu".to_string(), gpu.to_string()]);
        }
        form.push_option(&mut args, WEIGHTS, "--weights");
        form.push_option(&mut args, PIXEL_SIZE, "--pixel-size");
        form.push_option(&mut args, SCALE, "--scale");
        form.push_option(&mut args, TILE, "--tile");
        form.push_option(&mut args, OVERLAP, "--overlap");
        form.push_option(&mut args, TOLERANCE, "--tolerance");
        form.push_option(&mut args, CLASSES_IMAGE, "--classes-image");
        form.push_option(&mut args, OSM, "--osm");
        form.push_flag(&mut args, OSM_DOWNLOAD, "--osm-download");
        form.push_option(&mut args, OSM_SAVE, "--osm-save");
        form.push_option(&mut args, OVERPASS_URL, "--overpass-url");
        form.push_option(&mut args, OSM_GRID, "--osm-grid");
        form.push_flag(&mut args, NO_PHOTO, "--no-photo");
        form.push_option(&mut args, OSM_IMAGE, "--osm-image");
        Ok(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::form::command;
    use crate::tui::form::tests::{press, type_into};
    use ratatui::crossterm::event::KeyCode;

    fn screen() -> NetPhotoImageToMap {
        NetPhotoImageToMap::with(Probe::fixed(Snapshot::default()), false)
    }

    #[test]
    fn the_required_arguments_make_a_command() {
        let mut screen = screen();
        assert!(command(&screen).unwrap_err().contains("Pick"));
        type_into(&mut screen.form, RUN, "trainings/run");
        type_into(&mut screen.form, PHOTO, "ortho.jpg");
        assert_eq!(
            command(&screen).unwrap(),
            ["net", "photo", "image-to-map", "trainings/run", "ortho.jpg"]
        );
        type_into(&mut screen.form, PIXEL_SIZE, "0.5");
        type_into(&mut screen.form, CLASSES_IMAGE, "classes.png");
        assert_eq!(
            command(&screen).unwrap()[5..],
            ["--pixel-size", "0.5", "--classes-image", "classes.png"]
        );
    }

    #[test]
    fn openstreetmap_is_downloaded_and_read_alone() {
        let mut screen = screen();
        type_into(&mut screen.form, RUN, "trainings/run");
        type_into(&mut screen.form, PHOTO, "ortho.jpg");
        assert!(!screen.form.shown(OSM_SAVE));
        press(&mut screen.form, OSM_DOWNLOAD, KeyCode::Char(' '));
        screen.changed(OSM_DOWNLOAD);
        assert!(screen.form.shown(OSM_SAVE) && screen.form.shown(OVERPASS_URL));
        type_into(&mut screen.form, OSM_SAVE, "ortho.osm");
        press(&mut screen.form, NO_PHOTO, KeyCode::Char(' '));
        assert_eq!(
            command(&screen).unwrap()[5..],
            ["--osm-download", "--osm-save", "ortho.osm", "--no-photo"]
        );
    }

    /// A run folder is looked at as it is picked: a photo run shows its
    /// classes, anything else is marked.
    #[test]
    fn the_run_picked_shows_its_classes() {
        let folder = std::env::temp_dir().join(format!("mauro-photo-run-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let mut screen = screen();
        type_into(&mut screen.form, RUN, folder.to_str().unwrap());
        screen.changed(RUN);
        assert!(screen.look.is_none());

        let config = PhotoTrainingConfig::new()
            .with_classes(3)
            .with_ground_resolution(Some(0.5));
        std::fs::write(
            folder.join("training.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();
        std::fs::write(
            folder.join(CLASSES_FILE),
            r#"{"classes": [{"index": 1, "name": "water"}, {"index": 2, "name": "buildings"}]}"#,
        )
        .unwrap();
        screen.changed(RUN);
        let look = screen.look.clone().expect("a photo run");
        assert_eq!(look.classes.names[2], "buildings");
        assert_eq!(look.ground_resolution, Some(0.5));
        let (_, lines) = screen.panel().unwrap();
        assert!(lines.iter().any(|l| l.to_string().contains("water")));
        std::fs::remove_dir_all(&folder).ok();
    }
}
