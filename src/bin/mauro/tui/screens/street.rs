//! `mauro street`'s screen: the area (a map's ground, a point, a box),
//! which photos are wanted, and the Mapillary access token.
//!
//! The token is a field of its own kind, never shown as it is typed and
//! never put on the command line (which `ps` and a job's folder would show):
//! Ctrl+D on it saves it into `config/secrets.toml`, where `mauro street`
//! reads it itself. The panel says whether there is one, and where from.

use std::path::PathBuf;

use ratatui::style::Stylize;
use ratatui::text::Line;

use super::pair;
use crate::secrets::{self, Source};
use crate::tui::form::{Field, Form, Tool};
use crate::tui::widgets::{relative, Pick};

const AREA: usize = 0;
const MAP: usize = 1;
const MARGIN: usize = 2;
const POINT: usize = 3;
const SIZE: usize = 4;
const BOX: usize = 5;
const OUT: usize = 6;
const SINCE: usize = 8;
const UNTIL: usize = 9;
const PANO: usize = 10;
const SPACING: usize = 11;
const QUALITY: usize = 12;
const MAX: usize = 13;
const IMAGE_SIZE: usize = 14;
const LIST: usize = 15;
const VIEWS: usize = 17;
const FOV: usize = 18;
const PITCH: usize = 19;
const KEEP: usize = 20;
const TOKEN: usize = 22;

const A_MAP: &str = "a map's ground";
const AROUND: &str = "around a point";
const BBOX: &str = "a box";

/// Where the token `mauro street` will use comes from, as far as the
/// screen knows.
#[derive(Clone, Debug, PartialEq)]
enum Token {
    None,
    From(Source),
}

pub struct Street {
    form: Form,
    token: Token,
    /// The secrets file Ctrl+D on the token writes, where there is one.
    secrets: Option<PathBuf>,
}

impl Street {
    pub fn new() -> Self {
        let mut form = Form::new(
            &["street"],
            "Download",
            vec![
                Field::choice("Area", &[A_MAP, AROUND, BBOX]),
                Field::path("Map", Pick::Files(&["omap", "xmap"])).arg("map_file"),
                Field::text("Margin").arg("margin").unit("m on the ground"),
                Field::text("Point").arg("around").hint("lat,lon"),
                Field::text("Size").arg("size"),
                Field::text("Box")
                    .arg("bbox")
                    .hint("min_lon,min_lat,max_lon,max_lat"),
                Field::path("Output", Pick::Folder)
                    .arg("out")
                    .hint("<map>_street/ beside the map, or street/"),
                Field::heading("Which photos"),
                Field::text("Since")
                    .arg("since")
                    .hint("YYYY, YYYY-MM or YYYY-MM-DD"),
                Field::text("Until")
                    .arg("until")
                    .hint("YYYY, YYYY-MM or YYYY-MM-DD"),
                Field::choice("Panoramas", &["include", "exclude", "only"]).arg("pano"),
                Field::text("Min spacing").arg("min_spacing").unit("m"),
                Field::text("Min quality")
                    .arg("min_quality")
                    .hint("any, 0 to 1"),
                Field::text("At most").arg("max").hint("all of them"),
                Field::choice("Picture", &["2048", "1024", "256", "original"]).arg("image_size"),
                Field::toggle("List only").arg("list"),
                Field::heading("Rectified views"),
                Field::text("Panorama views").arg("views"),
                Field::text("View width").arg("fov").unit("degrees"),
                Field::text("View pitch").arg("pitch").unit("degrees up"),
                Field::toggle("Keep original").arg("keep_original"),
                Field::heading("Mapillary"),
                Field::secret("Token").help(
                    "Your Mapillary access token: the client token (MLY|...) of \
                     https://www.mapillary.com/dashboard/developers, not the client secret nor \
                     the authorization URL. Type it, then Ctrl+D saves it into \
                     config/secrets.toml (git-ignored), where mauro street reads it. It is \
                     never put on the command line. $MAPILLARY_ACCESS_TOKEN comes first.",
                ),
            ],
        );
        form.open_picker(MAP);
        let mut screen = Self {
            form,
            token: match secrets::mapillary_token() {
                Some((_, source)) => Token::From(source),
                None => Token::None,
            },
            secrets: secrets::file(),
        };
        screen.update();
        screen
    }

    fn update(&mut self) {
        let area = self.form.choice(AREA).to_string();
        self.form.show(MAP, area == A_MAP);
        self.form.show(MARGIN, area == A_MAP);
        self.form.show(POINT, area == AROUND);
        self.form.show(SIZE, area == AROUND);
        self.form.show(BOX, area == BBOX);
    }

    /// Adds `flag value` for choice `i` where it is not its default.
    fn push_choice(&self, args: &mut Vec<String>, i: usize, flag: &str) {
        if !self.form.is_default(i) {
            args.extend([flag.to_string(), self.form.choice_value(i).to_string()]);
        }
    }
}

impl Tool for Street {
    fn form(&self) -> &Form {
        &self.form
    }

    fn form_mut(&mut self) -> &mut Form {
        &mut self.form
    }

    fn explain(&self) -> fn(i32) -> Option<&'static str> {
        crate::street::exit_meaning
    }

    fn changed(&mut self, field: usize) {
        if field == AREA {
            self.update();
        }
    }

    fn save_default(&mut self, field: usize) -> Result<String, String> {
        if field != TOKEN {
            return self.form.save_default(field);
        }
        let token = self.form.text(TOKEN).to_string();
        if token.is_empty() {
            return Err("Type the token first, then Ctrl+D saves it.".into());
        }
        if !token.starts_with("MLY|") {
            return Err(
                "That is not a Mapillary client token, which starts with MLY| (the access \
                 token, not the client secret)."
                    .into(),
            );
        }
        let path = self.secrets.clone().ok_or_else(|| {
            format!(
                "There is no config folder to save it in: set ${} to a file, or ${}.",
                secrets::ENV,
                secrets::MAPILLARY_ENV
            )
        })?;
        let (table, key) = secrets::MAPILLARY;
        secrets::set(&path, table, key, &token)?;
        self.form.set_text(TOKEN, "");
        let shown = relative(&path).display().to_string();
        let notice = match &self.token {
            Token::From(Source::Environment) => format!(
                "Token saved in {shown}; ${} still comes first.",
                secrets::MAPILLARY_ENV
            ),
            _ => format!("Token saved in {shown} (never in git)."),
        };
        if self.token != Token::From(Source::Environment) {
            self.token = Token::From(Source::File(path));
        }
        Ok(notice)
    }

    fn args(&self) -> Result<Vec<String>, String> {
        let form = &self.form;
        if !form.text(TOKEN).is_empty() {
            return Err(
                "Save the token first: Ctrl+D on Token. It is never put on the command line."
                    .into(),
            );
        }
        let mut args = vec!["street".to_string()];
        match form.choice(AREA) {
            A_MAP => {
                let map = form.given(MAP).ok_or("Pick a map first (Enter on Map).")?;
                args.push(map.to_string());
                form.push_option(&mut args, MARGIN, "--margin");
            }
            AROUND => {
                let point = form
                    .given(POINT)
                    .ok_or("Give the point to look around, as lat,lon.")?;
                args.extend(["--around".to_string(), point.to_string()]);
                form.push_option(&mut args, SIZE, "--size");
            }
            _ => {
                let area = form
                    .given(BOX)
                    .ok_or("Give the box, as min_lon,min_lat,max_lon,max_lat.")?;
                args.extend(["--bbox".to_string(), area.to_string()]);
            }
        }
        form.push_option(&mut args, OUT, "--out");
        form.push_option(&mut args, SINCE, "--since");
        form.push_option(&mut args, UNTIL, "--until");
        self.push_choice(&mut args, PANO, "--pano");
        form.push_option(&mut args, SPACING, "--min-spacing");
        form.push_option(&mut args, QUALITY, "--min-quality");
        form.push_option(&mut args, MAX, "--max");
        self.push_choice(&mut args, IMAGE_SIZE, "--image-size");
        form.push_flag(&mut args, LIST, "--list");
        form.push_option(&mut args, VIEWS, "--views");
        form.push_option(&mut args, FOV, "--fov");
        form.push_option(&mut args, PITCH, "--pitch");
        form.push_flag(&mut args, KEEP, "--keep-original");
        Ok(args)
    }

    fn panel(&self) -> Option<(&'static str, Vec<Line<'static>>)> {
        let mut lines = vec![match &self.token {
            Token::From(Source::Environment) => {
                pair("Token", format!("from ${}", secrets::MAPILLARY_ENV)).green()
            }
            Token::From(Source::File(path)) => {
                pair("Token", format!("saved in {}", relative(path).display())).green()
            }
            Token::None => pair("Token", "none yet".to_string()).red(),
        }];
        if !self.form.text(TOKEN).is_empty() {
            lines.push(Line::from("Typed, not saved: Ctrl+D on Token saves it.").yellow());
        } else if self.token == Token::None {
            lines.push(Line::from(
                "Type your client token (MLY|...) into Token, then Ctrl+D.",
            ));
        }
        lines.push(Line::default());
        lines.push(Line::from("A folder a photo: its rectified views (level,"));
        lines.push(Line::from(
            "lens undone; a panorama's foto-000.jpg, foto-090.jpg...",
        ));
        lines.push(Line::from(
            "from north) and metadata.json; index.geojson and",
        ));
        lines.push(Line::from("ATTRIBUTION.txt beside them."));
        lines.push(Line::from(
            "Run it again to finish an interrupted download.",
        ));
        lines.push(Line::default());
        lines.push(Line::from("The photos are CC BY-SA 4.0: credit their authors.").dim());
        Some(("Mapillary", lines))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::form::command;
    use crate::tui::form::tests::{press, type_into};
    use ratatui::crossterm::event::KeyCode;

    /// The screen, with a secrets file of its own and no token, whatever
    /// the machine running the tests has.
    fn screen(secrets: Option<PathBuf>) -> Street {
        let mut screen = Street::new();
        if screen.form.in_picker() {
            press(&mut screen.form, MAP, KeyCode::Left);
        }
        screen.secrets = secrets;
        screen.token = Token::None;
        screen
    }

    #[test]
    fn a_map_a_point_or_a_box_makes_a_command() {
        let mut screen = screen(None);
        assert!(command(&screen).unwrap_err().contains("map"));
        type_into(&mut screen.form, MAP, "forest.omap");
        assert_eq!(command(&screen).unwrap(), ["street", "forest.omap"]);

        press(&mut screen.form, AREA, KeyCode::Right);
        screen.changed(AREA);
        assert!(!screen.form.shown(MAP) && screen.form.shown(POINT));
        assert!(command(&screen).unwrap_err().contains("point"));
        type_into(&mut screen.form, POINT, "44.5,11.3");
        assert_eq!(
            command(&screen).unwrap(),
            ["street", "--around", "44.5,11.3"]
        );

        press(&mut screen.form, AREA, KeyCode::Right);
        screen.changed(AREA);
        assert!(command(&screen).unwrap_err().contains("box"));
        type_into(&mut screen.form, BOX, "-3.71,40.41,-3.69,40.43");
        assert_eq!(
            command(&screen).unwrap(),
            ["street", "--bbox", "-3.71,40.41,-3.69,40.43"]
        );
    }

    #[test]
    fn the_filters_and_the_picture_go_on_the_command_line_when_changed() {
        let mut screen = screen(None);
        type_into(&mut screen.form, MAP, "forest.omap");
        type_into(&mut screen.form, SINCE, "2022");
        press(&mut screen.form, PANO, KeyCode::Right);
        press(&mut screen.form, IMAGE_SIZE, KeyCode::Right);
        screen.form.set_text(MAX, "100");
        press(&mut screen.form, LIST, KeyCode::Enter);
        screen.form.set_text(VIEWS, "8");
        screen.form.set_text(PITCH, "-5");
        press(&mut screen.form, KEEP, KeyCode::Enter);
        assert_eq!(
            command(&screen).unwrap(),
            [
                "street",
                "forest.omap",
                "--since",
                "2022",
                "--pano",
                "exclude",
                "--max",
                "100",
                "--image-size",
                "1024",
                "--list",
                "--views",
                "8",
                "--pitch",
                "-5",
                "--keep-original"
            ]
        );
    }

    #[test]
    fn the_token_is_saved_never_put_on_the_command_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secrets.toml");
        let mut screen = screen(Some(path.clone()));
        type_into(&mut screen.form, MAP, "forest.omap");
        type_into(&mut screen.form, TOKEN, "MLY|123|secret");
        // Typed and not saved: no command, and nowhere in it.
        let why = command(&screen).unwrap_err();
        assert!(why.contains("Ctrl+D") && !why.contains("secret"));
        // Not a client token.
        screen.form.set_text(TOKEN, "the-client-secret");
        assert!(screen.save_default(TOKEN).unwrap_err().contains("MLY|"));
        assert!(!path.exists());

        screen.form.set_text(TOKEN, "MLY|123|secret");
        let done = screen.save_default(TOKEN).unwrap();
        assert!(done.contains("saved") && !done.contains("secret|"));
        assert_eq!(
            secrets::get(&path, "mapillary", "access_token").as_deref(),
            Some("MLY|123|secret")
        );
        assert_eq!(screen.form.text(TOKEN), "");
        assert_eq!(screen.token, Token::From(Source::File(path)));
        let args = command(&screen).unwrap();
        assert!(args.iter().all(|a| !a.contains("MLY")), "{args:?}");
    }

    #[test]
    fn with_nowhere_to_save_it_says_so() {
        let mut screen = screen(None);
        screen.form.set_text(TOKEN, "MLY|123|secret");
        assert!(screen
            .save_default(TOKEN)
            .unwrap_err()
            .contains(secrets::ENV));
    }
}
