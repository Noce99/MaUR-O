//! `mauro street`'s command line: the exit codes it gives before it ever
//! reaches Mapillary.
//!
//! Everything past the token talks to Mapillary's API, which a test suite
//! has no business depending on (nor a token to do it with). What can be
//! pinned offline is that a wrong area, a map the tool cannot place and a
//! missing token are turned away with the documented codes, and that nothing
//! is written when they are.

mod common;

use assert_cmd::Command;

/// `mauro street` with no token anywhere: none in the environment, and a
/// secrets file that does not exist.
fn street(dir: &tempfile::TempDir) -> Command {
    let mut command = common::mauro().unwrap();
    command
        .env_remove("MAPILLARY_ACCESS_TOKEN")
        .env("MAURO_SECRETS", dir.path().join("no-secrets.toml"))
        .arg("street");
    command
}

/// `shapes.xmap` placed on the earth, near Bologna.
fn placed_map(dir: &tempfile::TempDir) -> std::path::PathBuf {
    let shapes = std::fs::read_to_string("tests/data/shapes.xmap").unwrap();
    let start = shapes.find("<georeferencing").unwrap();
    let end = shapes.find("</georeferencing>").unwrap() + "</georeferencing>".len();
    let georeferencing = r#"<georeferencing scale="10000"><projected_crs id="UTM"><spec language="PROJ.4">+proj=utm +datum=WGS84 +zone=32</spec><parameter>32</parameter><ref_point x="682364" y="4929128"/></projected_crs><geographic_crs id="Geographic coordinates"><spec language="PROJ.4">+proj=latlong +datum=WGS84</spec><ref_point_deg lat="44.49" lon="11.34"/></geographic_crs></georeferencing>"#;
    let path = dir.path().join("placed.xmap");
    std::fs::write(
        &path,
        format!("{}{georeferencing}{}", &shapes[..start], &shapes[end..]),
    )
    .unwrap();
    path
}

#[test]
fn an_area_is_needed() {
    let dir = tempfile::tempdir().unwrap();
    street(&dir).assert().code(1);
}

#[test]
fn a_map_and_a_box_are_one_too_many() {
    let dir = tempfile::tempdir().unwrap();
    street(&dir)
        .args(["tests/data/empty.xmap", "--bbox", "11,44,11.01,44.01"])
        .assert()
        .code(1);
}

#[test]
fn a_box_must_be_one() {
    let dir = tempfile::tempdir().unwrap();
    street(&dir)
        .args(["--bbox", "11,44,10,45"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("bounding box"));
    street(&dir)
        .args(["--around", "44.5"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("lat,lon"));
}

#[test]
fn dates_must_be_dates_in_order() {
    let dir = tempfile::tempdir().unwrap();
    street(&dir)
        .args(["--bbox", "11,44,11.01,44.01", "--since", "May 2023"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("not a date"));
    street(&dir)
        .args([
            "--bbox",
            "11,44,11.01,44.01",
            "--since",
            "2023",
            "--until",
            "2022",
        ])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("--since"));
    street(&dir)
        .args(["--bbox", "11,44,11.01,44.01", "--min-quality", "2"])
        .assert()
        .code(1);
}

#[test]
fn a_missing_map_cannot_be_read() {
    let dir = tempfile::tempdir().unwrap();
    street(&dir)
        .arg(dir.path().join("nowhere.omap"))
        .assert()
        .code(2);
    street(&dir)
        .arg("tests/data/bologna_sample.osm")
        .assert()
        .code(2);
}

#[test]
fn a_map_not_on_the_earth_is_turned_away() {
    let dir = tempfile::tempdir().unwrap();
    street(&dir)
        .arg("tests/data/empty.xmap")
        .assert()
        .code(3)
        .stderr(predicates::str::contains("georeferenced"));
    assert!(!std::path::Path::new("tests/data/empty_street").exists());
}

#[test]
fn without_a_token_it_says_where_to_put_one_and_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let map = placed_map(&dir);
    street(&dir)
        .arg(&map)
        .assert()
        .code(7)
        .stderr(predicates::str::contains("MAPILLARY_ACCESS_TOKEN"))
        .stderr(predicates::str::contains("no-secrets.toml"));
    assert!(!dir.path().join("placed_street").exists());

    let out = dir.path().join("out");
    street(&dir)
        .args(["--around", "44.49,11.34", "--out"])
        .arg(&out)
        .assert()
        .code(7);
    assert!(!out.exists());
}

#[test]
fn a_blank_token_is_no_token() {
    let dir = tempfile::tempdir().unwrap();
    let secrets = dir.path().join("no-secrets.toml");
    std::fs::write(&secrets, "[mapillary]\naccess_token = \"  \"\n").unwrap();
    street(&dir)
        .env("MAPILLARY_ACCESS_TOKEN", "")
        .args(["--around", "44.49,11.34"])
        .current_dir(dir.path())
        .assert()
        .code(7);
}
