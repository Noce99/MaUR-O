//! `mauro net overprint train`'s command line: a run on a tiny overprint
//! dataset, made here, to its evaluation, and the exit codes.

mod common;

use std::path::Path;

use assert_cmd::Command;
use predicates::str::contains;

/// Six small maps, a clean one and one with a course in each split; white
/// pictures, the courses a few purple strokes.
fn dataset(dir: &Path) {
    std::fs::create_dir_all(dir.join("images")).unwrap();
    std::fs::create_dir_all(dir.join("own")).unwrap();
    let mut labels = String::from(
        "key,answer,split,group,sha256,livelox_id,dir,scale,px_per_m,orig_width,orig_height,\
         width,height,px_per_mm,resize,own_courses\n",
    );
    for (key, (answer, split)) in [
        ("clean", "train"),
        ("course", "train"),
        ("clean", "val"),
        ("course", "val"),
        ("clean", "test"),
        ("course", "test"),
    ]
    .into_iter()
    .enumerate()
    {
        labels.push_str(&format!(
            "{key},{answer},{split},{key},x,{key},d,10000,0.6,160,96,160,96,5.9,paper,0\n"
        ));
        let mut image = image::RgbImage::from_pixel(160, 96, image::Rgb([255, 255, 255]));
        if answer == "course" {
            for i in 20..140 {
                for w in 0..3 {
                    image.put_pixel(i, 40 + w, image::Rgb([200, 30, 200]));
                }
            }
        }
        image.save(dir.join(format!("images/{key}.png"))).unwrap();
    }
    std::fs::write(dir.join("labels.csv"), labels).unwrap();
    std::fs::write(
        dir.join("courses.json"),
        r#"[{"id":0,"class":"x/y/H21","name":"H21","scale":10000,"controls":[
            {"x":-20,"y":-10,"kind":"start","code":"S1"},
            {"x":5,"y":-15,"kind":"control","code":"31"},
            {"x":-10,"y":12,"kind":"finish","code":"F1"}]}]"#,
    )
    .unwrap();
}

fn train(data: &Path, trainings: &Path) -> Command {
    let mut command = common::mauro().unwrap();
    command
        .args(["net", "overprint", "train"])
        .arg(data)
        .arg(trainings)
        .args(["--gpu", "0", "--workers", "1"]);
    command
}

#[test]
fn a_run_trains_and_writes_its_evaluation() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    dataset(&data);
    let trainings = dir.path().join("trainings");
    train(&data, &trainings)
        .args(["--epochs", "1", "--patience", "0"])
        .assert()
        .code(0);
    let runs: Vec<_> = std::fs::read_dir(&trainings)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(runs.len(), 1, "{runs:?}");
    let run = &runs[0];
    for file in [
        "training.json",
        "best.bpk",
        "evaluation.json",
        "scores.csv",
        "mistakes.csv",
    ] {
        assert!(run.join(file).is_file(), "no {file} in {}", run.display());
    }
    let scores = std::fs::read_to_string(run.join("scores.csv")).unwrap();
    // A header, then the four validation and test maps.
    assert_eq!(scores.lines().count(), 5, "{scores}");
}

#[test]
fn a_missing_dataset_cannot_start_a_run() {
    let dir = tempfile::tempdir().unwrap();
    train(&dir.path().join("nothing"), &dir.path().join("trainings"))
        .assert()
        .code(2)
        .stderr(contains("Error"));
}

#[test]
fn a_split_without_courses_cannot_start_a_run() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    dataset(&data);
    let labels = std::fs::read_to_string(data.join("labels.csv")).unwrap();
    std::fs::write(
        data.join("labels.csv"),
        labels.replace("course,val", "clean,val"),
    )
    .unwrap();
    train(&data, &dir.path().join("trainings"))
        .assert()
        .code(2)
        .stderr(contains("the val split needs maps with a course"));
}

#[test]
fn bad_values_are_usage_errors() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    dataset(&data);
    for args in [
        &["--min-scale", "1.2", "--max-scale", "1.0"][..],
        &["--recall", "0"],
        &["--epochs", "0"],
        &["--color-jitter", "1"],
        &["--course-weight=-1"],
    ] {
        train(&data, &dir.path().join("trainings"))
            .args(args)
            .assert()
            .code(1)
            .stderr(contains("Invalid value"));
    }
}
