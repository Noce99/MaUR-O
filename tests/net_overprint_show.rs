//! `mauro net overprint show`'s command line: courses drawn onto the clean
//! maps of a small overprint dataset, made here, and the exit codes.

mod common;

use std::path::Path;

use assert_cmd::Command;
use predicates::str::contains;

/// A dataset of three maps: two clean (one with a course of its own), one
/// with a course, white pictures all.
fn dataset(dir: &Path) {
    std::fs::create_dir_all(dir.join("images")).unwrap();
    std::fs::create_dir_all(dir.join("own")).unwrap();
    std::fs::write(
        dir.join("labels.csv"),
        "key,answer,split,group,sha256,livelox_id,dir,scale,px_per_m,orig_width,orig_height,\
         width,height,px_per_mm,resize,own_courses\n\
         1,clean,train,1,a,10,\"A, b\",10000,0.6,400,300,400,300,5.9,paper,1\n\
         2,clean,train,2,b,11,c,,,400,300,400,300,,none,0\n\
         3,course,val,3,c,12,d,10000,0.6,400,300,400,300,5.9,paper,0\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("courses.json"),
        r#"[{"id":0,"class":"x/y/H21","name":"H21","scale":10000,"controls":[
            {"x":-20,"y":-10,"kind":"start","code":"S1"},
            {"x":5,"y":-15,"kind":"control","code":"31"},
            {"x":15,"y":10,"kind":"control","code":"32"},
            {"x":-10,"y":12,"kind":"finish","code":"F1"}]}]"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("own/1.json"),
        r#"{"key":1,"courses":[{"class":"x/y/D21","controls":[
            {"x":60,"y":60,"kind":"start","code":"S1"},
            {"x":200,"y":90,"kind":"control","code":"40"},
            {"x":320,"y":220,"kind":"finish","code":"F1"}]}]}"#,
    )
    .unwrap();
    for key in 1..=3 {
        image::RgbImage::from_pixel(400, 300, image::Rgb([255, 255, 255]))
            .save(dir.join(format!("images/{key}.png")))
            .unwrap();
    }
}

fn show(data: &Path, into: &Path) -> Command {
    let mut command = common::mauro().unwrap();
    command
        .args(["net", "overprint", "show"])
        .arg(data)
        .arg(into);
    command
}

#[test]
fn samples_are_drawn_onto_clean_training_maps_with_a_mask_each() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    dataset(&data);
    let into = dir.path().join("out");
    show(&data, &into)
        .args(["--count", "6", "--seed", "3"])
        .assert()
        .success()
        .stdout(contains("6 samples written"));
    let samples: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(into.join("samples.json")).unwrap()).unwrap();
    let samples = samples.as_array().unwrap();
    assert_eq!(samples.len(), 6);
    for sample in samples {
        // Only the clean maps of the training split are drawn onto.
        assert!(["1", "2"].contains(&sample["key"].as_str().unwrap()));
        assert!(sample["drawn_pixels"].as_u64().unwrap() > 0, "{sample}");
        for file in ["image", "mask"] {
            assert!(into.join(sample[file].as_str().unwrap()).is_file());
        }
    }
}

#[test]
fn own_courses_only_come_from_maps_which_have_one() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    dataset(&data);
    let into = dir.path().join("out");
    show(&data, &into)
        .args(["--count", "3", "--course", "own"])
        .assert()
        .success();
    let text = std::fs::read_to_string(into.join("samples.json")).unwrap();
    assert_eq!(text.matches("\"from\": \"own\"").count(), 3, "{text}");
    assert!(!text.contains("\"key\": \"2\""));
}

#[test]
fn a_missing_dataset_or_an_unknown_key_is_exit_code_2() {
    let dir = tempfile::tempdir().unwrap();
    show(&dir.path().join("nothing"), &dir.path().join("out"))
        .assert()
        .code(2)
        .stderr(contains("labels.csv"));
    let data = dir.path().join("data");
    dataset(&data);
    show(&data, &dir.path().join("out"))
        .args(["--key", "99"])
        .assert()
        .code(2)
        .stderr(contains("no map has the key 99"));
}
