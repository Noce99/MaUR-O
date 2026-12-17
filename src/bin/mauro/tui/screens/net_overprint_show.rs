//! `mauro net overprint show`'s screen: courses drawn onto clean maps of the
//! overprint dataset, as the overprint network will be trained on them.

use crate::tui::form::{Field, Form, Tool};
use crate::tui::widgets::Pick;

const DATASET: usize = 0;
const INTO: usize = 1;
const COUNT: usize = 2;
const SPLIT: usize = 3;
const COURSE: usize = 4;
const KEYS: usize = 5;
const SEED: usize = 6;

pub struct NetOverprintShow {
    form: Form,
}

impl NetOverprintShow {
    pub fn new() -> Self {
        let form = Form::new(
            &["net", "overprint", "show"],
            "Draw",
            vec![
                Field::path("Dataset", Pick::Folder).arg("dataset"),
                Field::path("Into", Pick::Folder).arg("into"),
                Field::text("Count").arg("count").unit("samples"),
                Field::choice("Split", &["train", "val", "test"]).arg("split"),
                Field::choice("Course", &["any", "own", "library"]).arg("course"),
                Field::text("Keys").arg("keys"),
                Field::text("Seed").arg("seed"),
            ],
        );
        Self { form }
    }
}

impl Tool for NetOverprintShow {
    fn form(&self) -> &Form {
        &self.form
    }

    fn form_mut(&mut self) -> &mut Form {
        &mut self.form
    }

    fn explain(&self) -> fn(i32) -> Option<&'static str> {
        crate::net_overprint_show::exit_meaning
    }

    fn args(&self) -> Result<Vec<String>, String> {
        let form = &self.form;
        let mut args = vec!["net", "overprint", "show"]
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
        for (field, flag) in [(SPLIT, "--split"), (COURSE, "--course")] {
            if !form.is_default(field) {
                args.extend([flag.to_string(), form.choice(field).to_string()]);
            }
        }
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
        let mut screen = NetOverprintShow::new();
        type_into(&mut screen.form, DATASET, "data");
        let base = command(&screen).unwrap();
        assert_eq!(base[..3], ["net", "overprint", "show"]);
        type_into(&mut screen.form, KEYS, "12, 34");
        let args = command(&screen).unwrap();
        assert!(args.ends_with(&["--key".into(), "12".into(), "--key".into(), "34".into()]));
    }
}
