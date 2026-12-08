//! `mauro net terrain show`'s command line: samples drawn from a small
//! terrain mask dataset, made here, and the exit codes.

mod common;

use std::path::Path;

use assert_cmd::Command;
use predicates::str::contains;

/// A dataset of three maps: a green map with a black title above it on
/// white paper, the map's mask its terrain.
fn dataset(dir: &Path) {
    std::fs::create_dir_all(dir.join("images")).unwrap();
    std::fs::create_dir_all(dir.join("masks")).unwrap();
    std::fs::write(
        dir.join("labels.csv"),
        "key,answer,split,group,sha256,livelox_id,dir,scale,px_per_m,orig_width,orig_height,\
         width,height,px_per_mm,resize,terrain,ms\n\
         1,clean,train,1,a,10,\"A, b\",10000,0.6,400,300,400,300,5.9,paper,0.5,1000\n\
         2,course,train,2,b,11,c,,,400,300,400,300,,none,0.5,\n\
         3,clean,test,3,c,12,d,10000,0.6,400,300,400,300,5.9,paper,0.5,2000\n",
    )
    .unwrap();
    for key in 1..=3 {
        let mut image = image::RgbImage::from_pixel(400, 300, image::Rgb([255, 255, 255]));
        let mut mask = image::GrayImage::new(400, 300);
        for y in 60..280 {
            for x in 40..360 {
                image.put_pixel(x, y, image::Rgb([110, 190, 80]));
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        for y in 15..45 {
            for x in 80..320 {
                if (x / 5 + y / 5) % 2 == 0 {
                    image.put_pixel(x, y, image::Rgb([0, 0, 0]));
                }
            }
        }
        image.save(dir.join(format!("images/{key}.png"))).unwrap();
        mask.save(dir.join(format!("masks/{key}.png"))).unwrap();
    }
}

fn show(data: &Path, into: &Path) -> Command {
    let mut command = common::mauro().unwrap();
    command.args(["net", "terrain", "show"]).arg(data).arg(into);
    command
}

fn samples(into: &Path) -> Vec<serde_json::Value> {
    let text = std::fs::read_to_string(into.join("samples.json")).unwrap();
    serde_json::from_str::<serde_json::Value>(&text)
        .unwrap()
        .as_array()
        .unwrap()
        .clone()
}

#[test]
fn samples_of_the_split_come_with_their_mask_and_recipe() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    dataset(&data);
    let into = dir.path().join("out");
    show(&data, &into)
        .args(["--count", "8", "--seed", "3", "--long-side", "200"])
        .assert()
        .success()
        .stdout(contains("8 samples written"));
    let samples = samples(&into);
    assert_eq!(samples.len(), 8);
    for sample in &samples {
        // Only the maps of the training split, and pieces only from them.
        assert!(["1", "2"].contains(&sample["key"].as_str().unwrap()));
        for donor in sample["donors"].as_array().unwrap() {
            assert!(["1", "2"].contains(&donor.as_str().unwrap()), "{sample}");
        }
        let long = sample["recipe"]["long_side"].as_u64().unwrap();
        assert!((160..=250).contains(&long), "{sample}");
        let image = image::open(into.join(sample["image"].as_str().unwrap())).unwrap();
        let mask = image::open(into.join(sample["mask"].as_str().unwrap())).unwrap();
        assert_eq!(image.width().max(image.height()) as u64, long);
        assert_eq!(
            (image.width(), image.height()),
            (mask.width(), mask.height())
        );
        assert!(into.join(sample["overlay"].as_str().unwrap()).is_file());
    }
}

#[test]
fn plain_samples_are_only_resized() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    dataset(&data);
    let into = dir.path().join("out");
    show(&data, &into)
        .args([
            "--count",
            "2",
            "--split",
            "test",
            "--plain",
            "--long-side",
            "200",
        ])
        .assert()
        .success();
    for sample in samples(&into) {
        assert_eq!(sample["key"], "3");
        assert_eq!(
            (sample["width"].as_u64(), sample["height"].as_u64()),
            (Some(200), Some(150))
        );
        assert!(sample["recipe"]["sheet"].is_null());
        assert!(
            (sample["terrain"].as_f64().unwrap() - 0.5867).abs() < 0.01,
            "{sample}"
        );
    }
}

#[test]
fn a_missing_dataset_an_empty_split_or_an_unknown_key_is_exit_code_2() {
    let dir = tempfile::tempdir().unwrap();
    show(&dir.path().join("nothing"), &dir.path().join("out"))
        .assert()
        .code(2)
        .stderr(contains("labels.csv"));
    let data = dir.path().join("data");
    dataset(&data);
    show(&data, &dir.path().join("out"))
        .args(["--split", "val"])
        .assert()
        .code(2)
        .stderr(contains("no map in the val split"));
    show(&data, &dir.path().join("out"))
        .args(["--key", "99"])
        .assert()
        .code(2)
        .stderr(contains("no map has the key 99"));
}
