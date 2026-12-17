//! `mauro net overprint train`'s screen: OrMaI's overprint dataset, and how
//! the run goes. It runs detached, as the other trainings do, and the home
//! screen's job panel is its dashboard, so `--dashboard` is not offered.
//! Beside the form, how many maps of each split have a course.

use ratatui::style::Stylize;
use ratatui::text::Line;

use maur_o::net::overprint::data::{
    parse_labels, Answer, MapEntry, Split, COURSES_FILE, LABELS_FILE,
};

use super::pair;
use crate::tui::form::{Field, Form, Tool, CHOICE_NOTE};
use crate::tui::gpu::{Probe, Snapshot};
use crate::tui::widgets::Pick;

const DATASET: usize = 0;
const TRAININGS: usize = 1;
const GPU: usize = 2;
const EPOCHS: usize = 3;
const BATCH_SIZE: usize = 4;
const BATCH_PIXELS: usize = 5;
const MAX_PIXELS: usize = 6;
const LEARNING_RATE: usize = 7;
const WEIGHT_DECAY: usize = 8;
const MIN_SCALE: usize = 9;
const MAX_SCALE: usize = 10;
const COLOR_JITTER: usize = 11;
const COURSE_WEIGHT: usize = 12;
const POSITIVE_CELL_WEIGHT: usize = 13;
const CELL_LOSS_WEIGHT: usize = 14;
const SHARPNESS: usize = 15;
const RECALL: usize = 16;
const PATIENCE: usize = 17;
const WORKERS: usize = 18;
const SEED: usize = 19;

/// The options written as `--flag value` when they differ from their
/// defaults.
const OPTIONS: [(usize, &str); 16] = [
    (EPOCHS, "--epochs"),
    (BATCH_SIZE, "--batch-size"),
    (BATCH_PIXELS, "--batch-pixels"),
    (MAX_PIXELS, "--max-pixels"),
    (LEARNING_RATE, "--learning-rate"),
    (WEIGHT_DECAY, "--weight-decay"),
    (MIN_SCALE, "--min-scale"),
    (MAX_SCALE, "--max-scale"),
    (COLOR_JITTER, "--color-jitter"),
    (COURSE_WEIGHT, "--course-weight"),
    (POSITIVE_CELL_WEIGHT, "--positive-cell-weight"),
    (CELL_LOSS_WEIGHT, "--cell-loss-weight"),
    (SHARPNESS, "--sharpness"),
    (RECALL, "--recall"),
    (PATIENCE, "--patience"),
    (WORKERS, "--workers"),
];

/// What the dataset picked holds: its maps, or why it cannot be read.
type Look = Result<Vec<MapEntry>, String>;

pub struct NetOverprintTrain {
    form: Form,
    probe: Probe,
    gpus: Snapshot,
    look: Option<Look>,
}

impl NetOverprintTrain {
    pub fn new() -> Self {
        Self::with(Probe::start(), crate::net_train::ON_GPU)
    }

    fn with(probe: Probe, on_gpu: bool) -> Self {
        let mut form = Form::new(
            &["net", "overprint", "train"],
            "Train",
            vec![
                Field::path("Dataset", Pick::Folder).arg("dataset"),
                Field::path("Trainings", Pick::Folder).arg("trainings"),
                Field::choice("GPU", &["0"]).arg("gpu"),
                Field::text("Epochs").arg("epochs"),
                Field::text("Batch size").arg("batch_size").unit("maps"),
                Field::text("Batch pixels").arg("batch_pixels").unit("px"),
                Field::text("Max pixels").arg("max_pixels").unit("px"),
                Field::text("Learning rate").arg("learning_rate"),
                Field::text("Weight decay").arg("weight_decay"),
                Field::text("Min scale").arg("min_scale"),
                Field::text("Max scale").arg("max_scale"),
                Field::text("Color jitter").arg("color_jitter"),
                Field::text("Course weight").arg("course_weight"),
                Field::text("Positive cell weight").arg("positive_cell_weight"),
                Field::text("Cell loss weight").arg("cell_loss_weight"),
                Field::text("Sharpness").arg("sharpness"),
                Field::text("Recall").arg("recall"),
                Field::text("Patience").arg("patience").unit("epochs"),
                Field::text("Workers").arg("workers"),
                Field::text("Seed").arg("seed"),
            ],
        );
        let default_gpu = form.default(GPU).unwrap_or("0").to_string();
        form.set_choices(GPU, vec![default_gpu]);
        form.show(GPU, on_gpu);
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

    /// Reads the labels of the dataset picked, and marks it red where they
    /// cannot be read.
    fn read_dataset(&mut self) {
        let dir = self.form.given(DATASET).map(std::path::PathBuf::from);
        self.look = dir.map(|dir| {
            if !dir.join(COURSES_FILE).is_file() {
                return Err(format!(
                    "No {COURSES_FILE} in it: unpack overprint-v1.zip here."
                ));
            }
            std::fs::read_to_string(dir.join(LABELS_FILE))
                .map_err(|_| format!("No {LABELS_FILE} in it: unpack overprint-v1.zip here."))
                .and_then(|text| parse_labels(&text).map_err(|e| e.to_string()))
        });
        let problem = self.look.as_ref().and_then(|look| look.clone().err());
        self.form.set_problem(DATASET, problem);
    }
}

impl Tool for NetOverprintTrain {
    fn form(&self) -> &Form {
        &self.form
    }

    fn form_mut(&mut self) -> &mut Form {
        &mut self.form
    }

    fn explain(&self) -> fn(i32) -> Option<&'static str> {
        crate::net_overprint_train::exit_meaning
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
        let Ok(maps) = self.look.as_ref()? else {
            return None;
        };
        let mut lines = vec![pair("Maps", maps.len().to_string())];
        for split in Split::ALL {
            let of = |answer| {
                maps.iter()
                    .filter(|m| m.split == split && m.answer == answer)
                    .count()
            };
            lines.push(pair(
                split.as_str(),
                format!(
                    "{} with a course, {} clean",
                    of(Answer::Course),
                    of(Answer::Clean)
                ),
            ));
        }
        let unknown = maps.iter().filter(|m| m.px_per_mm.is_none()).count();
        if unknown > 0 {
            lines.push(
                Line::from(format!(
                    "{unknown} maps of unknown paper size: courses drawn at 4–6 px/mm."
                ))
                .dim(),
            );
        }
        Some(("Dataset", lines))
    }

    fn args(&self) -> Result<Vec<String>, String> {
        let form = &self.form;
        let mut args = vec!["net", "overprint", "train"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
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
        let gpu = form.choice_value(GPU);
        if form.shown(GPU) && Some(gpu) != form.default(GPU) {
            args.extend(["--gpu".to_string(), gpu.to_string()]);
        }
        for (field, flag) in OPTIONS {
            form.push_option(&mut args, field, flag);
        }
        form.push_option(&mut args, SEED, "--seed");
        Ok(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::form::command;
    use crate::tui::form::tests::type_into;

    fn screen() -> NetOverprintTrain {
        NetOverprintTrain::with(Probe::fixed(Snapshot::default()), false)
    }

    #[test]
    fn the_required_arguments_make_a_command() {
        let mut screen = screen();
        assert!(command(&screen).unwrap_err().contains("Pick"));
        type_into(&mut screen.form, DATASET, "data");
        assert_eq!(
            command(&screen).unwrap(),
            ["net", "overprint", "train", "data"]
        );
        type_into(&mut screen.form, EPOCHS, "3");
        type_into(&mut screen.form, SHARPNESS, "4");
        assert_eq!(
            command(&screen).unwrap()[4..],
            ["--epochs", "3", "--sharpness", "4"]
        );
    }

    #[test]
    fn the_panel_counts_each_split() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(COURSES_FILE), "[]").unwrap();
        std::fs::write(
            dir.path().join(LABELS_FILE),
            "key,answer,split,group,sha256,livelox_id,dir,scale,px_per_m,orig_width,\
             orig_height,width,height,px_per_mm,resize,own_courses\n\
             1,course,train,1,a,,d,,,10,10,10,10,5.9,paper,0\n\
             2,clean,train,2,a,,d,,,10,10,10,10,,none,0\n",
        )
        .unwrap();
        let mut screen = screen();
        type_into(&mut screen.form, DATASET, &dir.path().display().to_string());
        screen.changed(DATASET);
        let (_, lines) = screen.panel().unwrap();
        let text: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
        assert!(
            text.iter().any(|l| l.contains("1 with a course, 1 clean")),
            "{text:?}"
        );
        assert!(
            text.iter().any(|l| l.contains("1 maps of unknown")),
            "{text:?}"
        );
        type_into(&mut screen.form, DATASET, "no/such/folder");
        screen.changed(DATASET);
        assert!(screen.panel().is_none());
    }
}
