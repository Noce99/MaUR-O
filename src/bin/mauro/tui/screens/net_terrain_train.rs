//! `mauro net terrain train`'s screen: OrMaI's terrain mask dataset, and how
//! the run goes. It runs detached, as the other trainings do, and the home
//! screen's job panel is its dashboard, so `--dashboard` is not offered.
//! Beside the form, how many maps of each split have a mask, and a warning
//! when the run is to train on the test split.

use ratatui::style::Stylize;
use ratatui::text::Line;

use maur_o::net::overprint::data::Split;
use maur_o::net::terrain::data::{parse_labels, TerrainMap, LABELS_FILE};

use super::pair;
use crate::tui::form::{Field, Form, Tool, CHOICE_NOTE};
use crate::tui::gpu::{Probe, Snapshot};
use crate::tui::widgets::Pick;

const DATASET: usize = 0;
const TRAININGS: usize = 1;
const GPU: usize = 2;
const TRAIN_SPLIT: usize = 3;
const VALID_SPLIT: usize = 4;
const VALID_SHARE: usize = 5;
const EPOCHS: usize = 6;
const SAMPLES_PER_MAP: usize = 7;
const BATCH_SIZE: usize = 8;
const LONG_SIDE: usize = 9;
const LEARNING_RATE: usize = 10;
const WEIGHT_DECAY: usize = 11;
const DICE_WEIGHT: usize = 12;
const PATIENCE: usize = 13;
const WORKERS: usize = 14;
const SEED: usize = 15;

/// The options written as `--flag value` when they differ from their
/// defaults.
const OPTIONS: [(usize, &str); 10] = [
    (VALID_SHARE, "--valid-share"),
    (EPOCHS, "--epochs"),
    (SAMPLES_PER_MAP, "--samples-per-map"),
    (BATCH_SIZE, "--batch-size"),
    (LONG_SIDE, "--long-side"),
    (LEARNING_RATE, "--learning-rate"),
    (WEIGHT_DECAY, "--weight-decay"),
    (DICE_WEIGHT, "--dice-weight"),
    (PATIENCE, "--patience"),
    (WORKERS, "--workers"),
];

/// What the dataset picked holds: its maps, or why it cannot be read.
type Look = Result<Vec<TerrainMap>, String>;

pub struct NetTerrainTrain {
    form: Form,
    probe: Probe,
    gpus: Snapshot,
    look: Option<Look>,
}

impl NetTerrainTrain {
    pub fn new() -> Self {
        Self::with(Probe::start(), crate::net_train::ON_GPU)
    }

    fn with(probe: Probe, on_gpu: bool) -> Self {
        let splits = &["train", "val", "test"];
        let mut form = Form::new(
            &["net", "terrain", "train"],
            "Train",
            vec![
                Field::path("Dataset", Pick::Folder).arg("dataset"),
                Field::path("Trainings", Pick::Folder).arg("trainings"),
                Field::choice("GPU", &["0"]).arg("gpu"),
                Field::choice("Train split", splits).arg("train_split"),
                Field::choice("Valid split", splits).arg("valid_split"),
                Field::text("Valid share").arg("valid_share"),
                Field::text("Epochs").arg("epochs"),
                Field::text("Samples per map").arg("samples_per_map"),
                Field::text("Batch size").arg("batch_size").unit("samples"),
                Field::text("Long side").arg("long_side").unit("px"),
                Field::text("Learning rate").arg("learning_rate"),
                Field::text("Weight decay").arg("weight_decay"),
                Field::text("Dice weight").arg("dice_weight"),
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
        screen.changed(TRAIN_SPLIT);
        screen.tick();
        screen
    }

    /// Reads the labels of the dataset picked, and marks it red where they
    /// cannot be read.
    fn read_dataset(&mut self) {
        let dir = self.form.given(DATASET).map(std::path::PathBuf::from);
        self.look = dir.map(|dir| {
            std::fs::read_to_string(dir.join(LABELS_FILE))
                .map_err(|_| format!("No {LABELS_FILE} in it: unpack mask-v1.zip here."))
                .and_then(|text| parse_labels(&text).map_err(|e| e.to_string()))
        });
        let problem = self.look.as_ref().and_then(|look| look.clone().err());
        self.form.set_problem(DATASET, problem);
    }
}

impl Tool for NetTerrainTrain {
    fn form(&self) -> &Form {
        &self.form
    }

    fn form_mut(&mut self) -> &mut Form {
        &mut self.form
    }

    fn explain(&self) -> fn(i32) -> Option<&'static str> {
        crate::net_terrain_train::exit_meaning
    }

    fn changed(&mut self, field: usize) {
        if field == DATASET {
            self.read_dataset();
        }
        // The share only means something where one split is divided.
        let same = self.form.choice(TRAIN_SPLIT) == self.form.choice(VALID_SPLIT);
        self.form.show(VALID_SHARE, same);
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
        let mut lines = Vec::new();
        if let Some(Ok(maps)) = self.look.as_ref() {
            lines.push(pair("Masks", maps.len().to_string()));
            for split in Split::ALL {
                let n = maps.iter().filter(|m| m.split == split).count();
                lines.push(pair(split.as_str(), n.to_string()));
            }
        }
        if self.form.choice(TRAIN_SPLIT) == Split::Test.as_str() {
            lines.push(Line::from(""));
            lines.push(
                Line::from(
                    "Trains on the fixed test set: a first network to propose masks with, \
                     whose scores are not an evaluation.",
                )
                .yellow(),
            );
        }
        (!lines.is_empty()).then_some(("Dataset", lines))
    }

    fn args(&self) -> Result<Vec<String>, String> {
        let form = &self.form;
        let mut args = vec!["net", "terrain", "train"]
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
        for (field, flag) in [
            (TRAIN_SPLIT, "--train-split"),
            (VALID_SPLIT, "--valid-split"),
        ] {
            if !form.is_default(field) {
                args.extend([flag.to_string(), form.choice(field).to_string()]);
            }
        }
        for (field, flag) in OPTIONS {
            if form.shown(field) {
                form.push_option(&mut args, field, flag);
            }
        }
        form.push_option(&mut args, SEED, "--seed");
        Ok(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::form::command;
    use crate::tui::form::tests::{press, type_into};
    use ratatui::crossterm::event::KeyCode;

    /// Turns choice field `i` to `to`.
    fn choose(screen: &mut NetTerrainTrain, i: usize, to: &str) {
        for _ in 0..3 {
            if screen.form.choice(i) == to {
                break;
            }
            press(&mut screen.form, i, KeyCode::Right);
        }
        assert_eq!(screen.form.choice(i), to);
        screen.changed(i);
    }

    fn screen() -> NetTerrainTrain {
        NetTerrainTrain::with(Probe::fixed(Snapshot::default()), false)
    }

    #[test]
    fn the_required_arguments_make_a_command() {
        let mut screen = screen();
        assert!(command(&screen).unwrap_err().contains("Pick"));
        type_into(&mut screen.form, DATASET, "data");
        assert_eq!(
            command(&screen).unwrap(),
            ["net", "terrain", "train", "data"]
        );
        type_into(&mut screen.form, EPOCHS, "3");
        type_into(&mut screen.form, DICE_WEIGHT, "0.5");
        assert_eq!(
            command(&screen).unwrap()[4..],
            ["--epochs", "3", "--dice-weight", "0.5"]
        );
    }

    #[test]
    fn training_on_the_test_split_is_flagged_and_divided() {
        let mut screen = screen();
        type_into(&mut screen.form, DATASET, "data");
        assert!(!screen.form.shown(VALID_SHARE));
        choose(&mut screen, TRAIN_SPLIT, "test");
        choose(&mut screen, VALID_SPLIT, "test");
        assert!(screen.form.shown(VALID_SHARE));
        let args = command(&screen).unwrap();
        assert_eq!(
            args[4..],
            ["--train-split", "test", "--valid-split", "test"]
        );
        let (_, lines) = screen.panel().unwrap();
        let text: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
        assert!(
            text.iter().any(|l| l.contains("fixed test set")),
            "{text:?}"
        );
    }
}
