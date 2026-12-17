//! `mauro net photo train`'s screen: a dataset of photos and their classes
//! (and OpenStreetMap's, where it has them), the ResNet the encoder starts
//! from, and how the run goes. It runs
//! detached, as `mauro net train` does, and the home screen's job panel is
//! its dashboard, so `--dashboard` is not offered.

use ratatui::style::Stylize;
use ratatui::text::Line;

use maur_o::net::photo::data::{
    frame_has_osm, is_frame_folder, CLASSES_FILE, LABEL_FILE, LABEL_PREFIX,
};

use super::pair;
use crate::tui::form::{Field, Form, Tool, CHOICE_NOTE};
use crate::tui::gpu::{Probe, Snapshot};
use crate::tui::widgets::Pick;

const DATASET: usize = 0;
const TRAININGS: usize = 1;
const GPU: usize = 2;
const BACKBONE: usize = 3;
const BACKBONE_WEIGHTS: usize = 4;
const CLASSES: usize = 5;
const LABELS: usize = 6;
const EPOCHS: usize = 7;
const BATCH_SIZE: usize = 8;
const CROP: usize = 9;
const LEARNING_RATE: usize = 10;
const ENCODER_LR_SHARE: usize = 11;
const WEIGHT_DECAY: usize = 12;
const SPLIT_BLOCK: usize = 13;
const VALID_SHARE: usize = 14;
const COLOR_JITTER: usize = 15;
const BLUR_CHANCE: usize = 16;
const NO_FLIP: usize = 17;
const PATIENCE: usize = 18;
const WORKERS: usize = 19;
const FULL_CHANNELS: usize = 20;
const SEED: usize = 21;
const NO_OSM: usize = 22;
const OSM_DROPOUT: usize = 23;
const PHOTO_DROPOUT: usize = 24;
const OSM_CORRUPTION: usize = 25;
const OSM_SHIFT: usize = 26;
const PHOTO_SOURCES: usize = 27;
const SOURCE_WEIGHT: usize = 28;
const WARM_START: usize = 29;

/// What a dataset folder looks like from outside: how many frames, whether
/// it names its classes, and which sets of classes its first frame has.
#[derive(Clone, Debug, Default, PartialEq)]
struct Look {
    frames: usize,
    classes_json: bool,
    label_ids: Vec<String>,
    plain_labels: bool,
    osm: bool,
}

impl Look {
    /// Looks at `dir`, without reading any frame.
    fn of(dir: &std::path::Path) -> Option<Look> {
        let mut folders: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| is_frame_folder(p))
            .collect();
        folders.sort();
        let mut look = Look {
            frames: folders.len(),
            classes_json: dir.join(CLASSES_FILE).is_file(),
            ..Look::default()
        };
        if let Some(first) = folders.first() {
            look.osm = frame_has_osm(first);
            look.plain_labels = first.join(LABEL_FILE).is_file();
            look.label_ids = std::fs::read_dir(first)
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().into_string().ok()?;
                    Some(
                        name.strip_prefix(LABEL_PREFIX)?
                            .strip_suffix(".png")?
                            .to_string(),
                    )
                })
                .collect();
            look.label_ids.sort();
        }
        Some(look)
    }
}

pub struct NetPhotoTrain {
    form: Form,
    probe: Probe,
    gpus: Snapshot,
    /// What the dataset picked looks like, where it is a folder.
    look: Option<Look>,
}

impl NetPhotoTrain {
    pub fn new() -> Self {
        Self::with(Probe::start(), crate::net_train::ON_GPU)
    }

    fn with(probe: Probe, on_gpu: bool) -> Self {
        let mut form = Form::new(
            &["net", "photo", "train"],
            "Train",
            vec![
                Field::path("Dataset", Pick::Folder).arg("dataset"),
                Field::path("Trainings", Pick::Folder).arg("trainings"),
                Field::choice("GPU", &["0"]).arg("gpu"),
                Field::choice("Backbone", &["resnet34", "resnet18"]).arg("backbone"),
                Field::path("Backbone weights", Pick::Files(&["safetensors"]))
                    .arg("backbone_weights"),
                Field::path("Classes", Pick::Files(&["json"])).arg("classes"),
                Field::text("Labels").arg("labels"),
                Field::text("Epochs").arg("epochs"),
                Field::text("Batch size").arg("batch_size").unit("photos"),
                Field::text("Crop").arg("crop").unit("px"),
                Field::text("Learning rate").arg("learning_rate"),
                Field::text("Encoder LR share").arg("encoder_lr_share"),
                Field::text("Weight decay").arg("weight_decay"),
                Field::text("Split block").arg("split_block").unit("m"),
                Field::text("Valid share").arg("valid_share"),
                Field::text("Color jitter").arg("color_jitter"),
                Field::text("Blur chance").arg("blur_chance"),
                Field::toggle("No flip").arg("no_flip"),
                Field::text("Patience").arg("patience").unit("epochs"),
                Field::text("Workers").arg("workers"),
                Field::text("Full channels").arg("full_channels"),
                Field::text("Seed").arg("seed"),
                Field::toggle("No OSM").arg("no_osm"),
                Field::text("OSM dropout").arg("osm_dropout"),
                Field::text("Photo dropout").arg("photo_dropout"),
                Field::text("OSM corruption").arg("osm_corruption"),
                Field::text("OSM shift").arg("osm_shift").unit("px"),
                Field::text("Photo sources").arg("photo_sources"),
                Field::text("Source weights").arg("source_weight"),
                Field::path("Warm start", Pick::Folder).arg("warm_start"),
            ],
        );
        let default_gpu = form.default(GPU).unwrap_or("0").to_string();
        form.set_choices(GPU, vec![default_gpu]);
        form.show(GPU, on_gpu);
        form.open_picker(DATASET);
        let mut screen = Self {
            form,
            probe,
            gpus: Snapshot::default(),
            look: None,
        };
        screen.read_dataset();
        screen.tick();
        screen
    }

    /// Looks at the dataset picked, and marks it red where it holds no
    /// frame.
    fn read_dataset(&mut self) {
        let dir = self.form.given(DATASET).map(std::path::PathBuf::from);
        self.look = dir.as_deref().and_then(Look::of);
        let problem = match (&dir, &self.look) {
            (Some(_), None) => Some("There is no such folder.".to_string()),
            (Some(_), Some(look)) if look.frames == 0 => Some(
                "No frames in it: a frame is a folder with its photos, its classes and \
                 metadata.json."
                    .to_string(),
            ),
            _ => None,
        };
        self.form.set_problem(DATASET, problem);
    }
}

impl Tool for NetPhotoTrain {
    fn form(&self) -> &Form {
        &self.form
    }

    fn form_mut(&mut self) -> &mut Form {
        &mut self.form
    }

    fn explain(&self) -> fn(i32) -> Option<&'static str> {
        crate::net_photo_train::exit_meaning
    }

    fn changed(&mut self, field: usize) {
        if field == DATASET {
            self.read_dataset();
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

    fn background(&self) -> Option<&'static str> {
        Some(crate::jobs::TRAINING)
    }

    fn panel(&self) -> Option<(&'static str, Vec<Line<'static>>)> {
        let look = self.look.as_ref()?;
        let mut lines = vec![pair("Frames", look.frames.to_string())];
        lines.push(if look.classes_json {
            pair("Classes", CLASSES_FILE.to_string())
        } else if self.form.given(CLASSES).is_some() {
            pair("Classes", "the file picked".to_string())
        } else {
            Line::from(format!("No {CLASSES_FILE}: the classes will be numbered.")).dim()
        });
        if !look.plain_labels && look.label_ids.len() > 1 && self.form.given(LABELS).is_none() {
            lines.push(
                Line::from(format!(
                    "Several sets of classes ({}): say which in Labels.",
                    look.label_ids.join(", ")
                ))
                .red(),
            );
        } else if !look.plain_labels && !look.label_ids.is_empty() {
            lines.push(pair("Labels", look.label_ids.join(", ")));
        }
        lines.push(match (look.osm, self.form.on(NO_OSM)) {
            (true, false) => pair("OpenStreetMap", "read beside the photos".to_string()),
            (true, true) => pair("OpenStreetMap", "there, not read".to_string()),
            (false, _) => Line::from("No OpenStreetMap classes: the photos alone.").dim(),
        });
        if self.form.given(WARM_START).is_some() {
            lines.push(pair(
                "Starts from",
                "the warm start's best weights".to_string(),
            ));
        } else if self.form.given(BACKBONE_WEIGHTS).is_none() {
            lines.push(
                Line::from("No backbone weights: the encoder starts from random ones.").dim(),
            );
        }
        Some(("Dataset", lines))
    }

    fn args(&self) -> Result<Vec<String>, String> {
        let form = &self.form;
        let mut args = vec!["net".to_string(), "photo".to_string(), "train".to_string()];
        args.push(
            form.given(DATASET)
                .ok_or("Pick the dataset folder (Enter on Dataset).")?
                .to_string(),
        );
        if let Some(trainings) = form
            .given(TRAININGS)
            .filter(|_| !form.is_default(TRAININGS))
        {
            args.push(trainings.to_string());
        }
        for (field, flag) in [(GPU, "--gpu"), (BACKBONE, "--backbone")] {
            let value = form.choice_value(field);
            if form.shown(field) && Some(value) != form.default(field) {
                args.extend([flag.to_string(), value.to_string()]);
            }
        }
        for (field, flag) in [
            (BACKBONE_WEIGHTS, "--backbone-weights"),
            (CLASSES, "--classes"),
            (LABELS, "--labels"),
            (CROP, "--crop"),
            (PHOTO_SOURCES, "--photo-sources"),
            (SOURCE_WEIGHT, "--source-weight"),
            (WARM_START, "--warm-start"),
        ] {
            if let Some(value) = form.given(field) {
                args.extend([flag.to_string(), value.to_string()]);
            }
        }
        form.push_option(&mut args, EPOCHS, "--epochs");
        form.push_option(&mut args, BATCH_SIZE, "--batch-size");
        form.push_option(&mut args, LEARNING_RATE, "--learning-rate");
        form.push_option(&mut args, ENCODER_LR_SHARE, "--encoder-lr-share");
        form.push_option(&mut args, WEIGHT_DECAY, "--weight-decay");
        form.push_option(&mut args, SPLIT_BLOCK, "--split-block");
        form.push_option(&mut args, VALID_SHARE, "--valid-share");
        form.push_option(&mut args, COLOR_JITTER, "--color-jitter");
        form.push_option(&mut args, BLUR_CHANCE, "--blur-chance");
        form.push_flag(&mut args, NO_FLIP, "--no-flip");
        form.push_option(&mut args, PATIENCE, "--patience");
        form.push_option(&mut args, WORKERS, "--workers");
        form.push_option(&mut args, FULL_CHANNELS, "--full-channels");
        form.push_option(&mut args, SEED, "--seed");
        form.push_flag(&mut args, NO_OSM, "--no-osm");
        form.push_option(&mut args, OSM_DROPOUT, "--osm-dropout");
        form.push_option(&mut args, PHOTO_DROPOUT, "--photo-dropout");
        form.push_option(&mut args, OSM_CORRUPTION, "--osm-corruption");
        form.push_option(&mut args, OSM_SHIFT, "--osm-shift");
        Ok(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::form::command;
    use crate::tui::form::tests::{press, type_into};
    use ratatui::crossterm::event::KeyCode;

    fn screen() -> NetPhotoTrain {
        NetPhotoTrain::with(Probe::fixed(Snapshot::default()), false)
    }

    #[test]
    fn the_required_arguments_make_a_command() {
        let mut screen = screen();
        assert!(command(&screen).unwrap_err().contains("Pick"));
        type_into(&mut screen.form, DATASET, "photos");
        assert_eq!(
            command(&screen).unwrap(),
            ["net", "photo", "train", "photos"]
        );
        type_into(&mut screen.form, BACKBONE_WEIGHTS, "resnet34.safetensors");
        type_into(&mut screen.form, EPOCHS, "3");
        press(&mut screen.form, BACKBONE, KeyCode::Right);
        press(&mut screen.form, NO_FLIP, KeyCode::Char(' '));
        assert_eq!(
            command(&screen).unwrap()[4..],
            [
                "--backbone",
                "resnet18",
                "--backbone-weights",
                "resnet34.safetensors",
                "--epochs",
                "3",
                "--no-flip"
            ]
        );
    }

    #[test]
    fn the_panel_says_what_the_dataset_holds() {
        let dir = tempfile::tempdir().unwrap();
        for frame in ["00001", "00002"] {
            let f = dir.path().join(frame);
            std::fs::create_dir(&f).unwrap();
            std::fs::write(f.join(maur_o::net::photo::data::PHOTO_FILE), []).unwrap();
            std::fs::write(f.join("classi-aa.png"), []).unwrap();
            std::fs::write(f.join("classi-bb.png"), []).unwrap();
        }
        let mut screen = screen();
        type_into(&mut screen.form, DATASET, &dir.path().display().to_string());
        screen.changed(DATASET);
        let (_, lines) = screen.panel().unwrap();
        let text: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
        assert!(text[0].contains('2'), "{text:?}");
        assert!(text.iter().any(|l| l.contains("aa, bb")), "{text:?}");
        type_into(&mut screen.form, DATASET, "no/such/folder");
        screen.changed(DATASET);
        assert!(screen.panel().is_none());
    }

    #[test]
    fn the_openstreetmap_fields_make_their_flags() {
        let mut screen = screen();
        type_into(&mut screen.form, DATASET, "photos");
        press(&mut screen.form, NO_OSM, KeyCode::Char(' '));
        type_into(&mut screen.form, OSM_DROPOUT, "0.5");
        type_into(&mut screen.form, PHOTO_SOURCES, "google,it-bologna-2026");
        type_into(&mut screen.form, SOURCE_WEIGHT, "google=0.5");
        type_into(&mut screen.form, WARM_START, "trainings/PhotoUNet_x");
        assert_eq!(
            command(&screen).unwrap()[4..],
            [
                "--photo-sources",
                "google,it-bologna-2026",
                "--source-weight",
                "google=0.5",
                "--warm-start",
                "trainings/PhotoUNet_x",
                "--no-osm",
                "--osm-dropout",
                "0.5"
            ]
        );
    }

    #[test]
    fn the_panel_says_whether_openstreetmap_is_read() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("00001");
        std::fs::create_dir(&f).unwrap();
        std::fs::write(f.join("metadata.json"), "{}").unwrap();
        std::fs::write(f.join("classi.png"), []).unwrap();
        std::fs::write(f.join("osm-classi.png"), []).unwrap();
        let mut screen = screen();
        type_into(&mut screen.form, DATASET, &dir.path().display().to_string());
        screen.changed(DATASET);
        let text = |screen: &NetPhotoTrain| -> String {
            let (_, lines) = screen.panel().unwrap();
            lines
                .iter()
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert!(
            text(&screen).contains("read beside the photos"),
            "{}",
            text(&screen)
        );
        press(&mut screen.form, NO_OSM, KeyCode::Char(' '));
        assert!(text(&screen).contains("not read"), "{}", text(&screen));
    }
}
