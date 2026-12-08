//! `mauro net terrain show`'s screen: samples of the terrain mask dataset,
//! as the terrain network will be trained on them.

use crate::tui::form::{Field, Form, Tool};
use crate::tui::widgets::Pick;

const DATASET: usize = 0;
const INTO: usize = 1;
const COUNT: usize = 2;
const SPLIT: usize = 3;
const LONG_SIDE: usize = 4;
const PLAIN: usize = 5;
const KEYS: usize = 6;
const SEED: usize = 7;

pub struct NetTerrainShow {
    form: Form,
}

impl NetTerrainShow {
    pub fn new() -> Self {
        let form = Form::new(
            &["net", "terrain", "show"],
            "Draw",
            vec![
                Field::path("Dataset", Pick::Folder).arg("dataset"),
                Field::path("Into", Pick::Folder).arg("into"),
                Field::text("Count").arg("count").unit("samples"),
                Field::choice("Split", &["train", "val", "test"]).arg("split"),
                Field::text("Long side").arg("long_side").unit("px"),
                Field::toggle("Plain").arg("plain"),
                Field::text("Keys").arg("keys"),
                Field::text("Seed").arg("seed"),
            ],
        );
        Self { form }
    }
}

impl Tool for NetTerrainShow {
    fn form(&self) -> &Form {
        &self.form
    }

    fn form_mut(&mut self) -> &mut Form {
        &mut self.form
    }

    fn explain(&self) -> fn(i32) -> Option<&'static str> {
        crate::net_terrain_show::exit_meaning
    }

    fn args(&self) -> Result<Vec<String>, String> {
        let form = &self.form;
        let mut args = vec!["net", "terrain", "show"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        args.push(
            form.given(DATASET)
                .ok_or("Pick the dataset folder (Enter on Dataset).")?
                .to_string(),
        );
        if let Some(into) = form.given(INTO).filter(|_| !form.is_default(INTO)) {
            args.push(into.to_string());
        }
        form.push_option(&mut args, COUNT, "--count");
        if !form.is_default(SPLIT) {
            args.extend(["--split".to_string(), form.choice(SPLIT).to_string()]);
        }
        form.push_option(&mut args, LONG_SIDE, "--long-side");
        form.push_flag(&mut args, PLAIN, "--plain");
        // Keys, separated by spaces or commas: one --key each.
        if let Some(keys) = form.given(KEYS) {
            for key in keys.split([' ', ',']).filter(|k| !k.is_empty()) {
                args.extend(["--key".to_string(), key.to_string()]);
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
    use crate::tui::form::tests::type_into;

    #[test]
    fn the_defaults_make_a_command_and_keys_are_one_flag_each() {
        let mut screen = NetTerrainShow::new();
        type_into(&mut screen.form, DATASET, "data");
        let base = command(&screen).unwrap();
        assert_eq!(base[..3], ["net", "terrain", "show"]);
        assert!(!base.contains(&"--plain".to_string()));
        type_into(&mut screen.form, KEYS, "12, 34");
        let args = command(&screen).unwrap();
        assert!(args.ends_with(&["--key".into(), "12".into(), "--key".into(), "34".into()]));
    }

    #[test]
    fn a_split_changed_is_given() {
        let mut screen = NetTerrainShow::new();
        type_into(&mut screen.form, DATASET, "data");
        assert!(!command(&screen).unwrap().contains(&"--split".to_string()));
        crate::tui::form::tests::press(
            &mut screen.form,
            SPLIT,
            ratatui::crossterm::event::KeyCode::Right,
        );
        let args = command(&screen).unwrap();
        let at = args.iter().position(|a| a == "--split").unwrap();
        assert_eq!(args[at + 1], "val");
    }
}
