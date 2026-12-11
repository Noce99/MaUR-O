//! `mauro net terrain image-to-mask`'s screen: a terrain run, the pictures to
//! read with it (files, a dataset folder, or a folder of pictures), and where
//! the proposals for OrMaI go, and of how many maps an overlay is drawn.

use crate::tui::form::{Field, Form, Tool, CHOICE_NOTE};
use crate::tui::gpu::{Probe, Snapshot};
use crate::tui::widgets::Pick;

const RUN: usize = 0;
const INTO: usize = 1;
const INPUTS: usize = 2;
const SPLIT: usize = 3;
const GPU: usize = 4;
const WEIGHTS: usize = 5;
const TOLERANCE: usize = 6;
const MIN_AREA: usize = 7;
const OVERLAY_EVERY: usize = 8;

/// What the split field offers: every map of a dataset folder, or one split's.
const SPLITS: [&str; 4] = ["all", "train", "val", "test"];

pub struct NetTerrainImageToMask {
    form: Form,
    probe: Probe,
    gpus: Snapshot,
}

impl NetTerrainImageToMask {
    pub fn new() -> Self {
        Self::with(Probe::start(), crate::net_train::ON_GPU)
    }

    fn with(probe: Probe, on_gpu: bool) -> Self {
        let mut form = Form::new(
            &["net", "terrain", "image-to-mask"],
            "Read",
            vec![
                Field::path("Run folder", Pick::Folder).arg("run"),
                Field::path("Into", Pick::Folder).arg("into"),
                Field::paths("Pictures", Pick::FileOrFolder(&["png", "jpg", "jpeg"])).arg("inputs"),
                Field::choice("Split", &SPLITS).arg("split"),
                Field::choice("GPU", &["0"]).arg("gpu"),
                Field::text("Weights").arg("weights"),
                Field::text("Tolerance").arg("tolerance").unit("px"),
                Field::text("Min area").arg("min_area").unit("px"),
                Field::text("Overlay every")
                    .arg("overlay_every")
                    .unit("maps"),
            ],
        );
        let default_gpu = form.default(GPU).unwrap_or("0").to_string();
        form.set_choices(GPU, vec![default_gpu]);
        form.show(GPU, on_gpu);
        let mut screen = Self {
            form,
            probe,
            gpus: Snapshot::default(),
        };
        screen.tick();
        screen
    }
}

impl Tool for NetTerrainImageToMask {
    fn form(&self) -> &Form {
        &self.form
    }

    fn form_mut(&mut self) -> &mut Form {
        &mut self.form
    }

    fn explain(&self) -> fn(i32) -> Option<&'static str> {
        crate::net_terrain_image_to_mask::exit_meaning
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

    fn args(&self) -> Result<Vec<String>, String> {
        let form = &self.form;
        let mut args = vec!["net", "terrain", "image-to-mask"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        args.push(
            form.given(RUN)
                .ok_or("Pick the run folder (Enter on Run folder).")?
                .to_string(),
        );
        args.push(
            form.given(INTO)
                .ok_or("Pick where the proposals go (Enter on Into).")?
                .to_string(),
        );
        let inputs: Vec<&str> = form
            .text(INPUTS)
            .split(';')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .collect();
        if inputs.is_empty() {
            return Err("Pick the pictures to read (Enter on Pictures).".to_string());
        }
        args.extend(inputs.into_iter().map(String::from));
        if form.choice(SPLIT) != SPLITS[0] {
            args.extend(["--split".to_string(), form.choice(SPLIT).to_string()]);
        }
        let gpu = form.choice_value(GPU);
        if form.shown(GPU) && Some(gpu) != form.default(GPU) {
            args.extend(["--gpu".to_string(), gpu.to_string()]);
        }
        form.push_option(&mut args, WEIGHTS, "--weights");
        form.push_option(&mut args, TOLERANCE, "--tolerance");
        form.push_option(&mut args, MIN_AREA, "--min-area");
        form.push_option(&mut args, OVERLAY_EVERY, "--overlay-every");
        Ok(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::form::command;
    use crate::tui::form::tests::{press, type_into};
    use ratatui::crossterm::event::KeyCode;

    #[test]
    fn a_run_a_folder_and_pictures_make_a_command() {
        let mut screen = NetTerrainImageToMask::with(Probe::fixed(Snapshot::default()), false);
        assert!(command(&screen).unwrap_err().contains("run folder"));
        type_into(&mut screen.form, RUN, "trainings/run");
        type_into(&mut screen.form, INTO, "proposals");
        assert!(command(&screen).unwrap_err().contains("pictures"));
        type_into(&mut screen.form, INPUTS, "dataset/overprint-v1; a.png");
        assert_eq!(
            command(&screen).unwrap(),
            [
                "net",
                "terrain",
                "image-to-mask",
                "trainings/run",
                "proposals",
                "dataset/overprint-v1",
                "a.png"
            ]
        );
        press(&mut screen.form, SPLIT, KeyCode::Right);
        type_into(&mut screen.form, MIN_AREA, "100");
        type_into(&mut screen.form, OVERLAY_EVERY, "0");
        assert_eq!(
            command(&screen).unwrap()[7..],
            [
                "--split",
                "train",
                "--min-area",
                "100",
                "--overlay-every",
                "0"
            ]
        );
    }
}
