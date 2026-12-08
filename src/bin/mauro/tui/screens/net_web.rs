//! `mauro net web`'s screen: the folder of runs, and where the test page is served.
//!
//! The server is a job: started detached, it goes on with the interface
//! closed, and is listed (and stopped) under the jobs panel's Servers tab,
//! whose screen shows the address to open.

use crate::tui::form::{Field, Form, Tool};
use crate::tui::widgets::Pick;

const RUNS: usize = 0;
const BIND: usize = 1;
const PORT: usize = 2;

pub struct NetWeb {
    form: Form,
}

impl NetWeb {
    pub fn new() -> Self {
        let form = Form::new(
            &["net", "web"],
            "Serve",
            vec![
                Field::path("Runs folder", Pick::Folder).arg("runs"),
                Field::text("Bind").arg("bind"),
                Field::text("Port").arg("port"),
            ],
        );
        Self { form }
    }
}

impl Tool for NetWeb {
    fn form(&self) -> &Form {
        &self.form
    }

    fn form_mut(&mut self) -> &mut Form {
        &mut self.form
    }

    fn explain(&self) -> fn(i32) -> Option<&'static str> {
        crate::net_web::exit_meaning
    }

    fn background(&self) -> Option<&'static str> {
        Some(crate::jobs::SERVER)
    }

    fn args(&self) -> Result<Vec<String>, String> {
        let form = &self.form;
        let mut args = vec!["net".to_string(), "web".to_string()];
        form.push_option(&mut args, RUNS, "--runs");
        form.push_option(&mut args, BIND, "--bind");
        form.push_option(&mut args, PORT, "--port");
        Ok(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::form::command;
    use crate::tui::form::tests::type_into;

    #[test]
    fn it_needs_nothing_and_builds_the_plain_command() {
        let screen = NetWeb::new();
        assert_eq!(command(&screen).unwrap(), ["net", "web"]);
    }

    #[test]
    fn the_port_is_passed_on() {
        let mut screen = NetWeb::new();
        type_into(&mut screen.form, PORT, "9000");
        let command = command(&screen).unwrap();
        assert!(
            command.windows(2).any(|w| w == ["--port", "9000"]),
            "{command:?}"
        );
    }
}
