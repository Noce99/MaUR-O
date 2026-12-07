//! A run of `mauro net photo train`, start to finish, on a dataset of a dozen
//! tiny frames made here, and the ways it refuses to start.
//!
//! The run is there for what a unit test cannot reach: the learner burn
//! drives with two learning-rate groups, the split by place, the metrics of
//! every class, and the run folder they all leave behind.

mod common;

use std::path::{Path, PathBuf};

use assert_cmd::Command;
use image::{GenericImageView, GrayImage, Luma, Rgb, RgbImage};

fn mauro() -> Command {
    common::mauro().unwrap()
}

/// The side of a frame, pixels.
const SIZE: u32 = 64;

/// A dataset of twelve frames, six in each of two squares a kilometre
/// apart, each a photo whose colour says its class: the background, two
/// classes, and a strip to ignore.
fn dataset(into: &Path) -> PathBuf {
    let folder = into.join("photos");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(
        folder.join("classes.json"),
        r##"{"background": {"index": 0, "name": "background", "color": "#ffffff"},
            "classes": [{"index": 1, "name": "water", "color": "#1e90ff"},
                        {"index": 2, "name": "buildings", "color": "#808080"}]}"##,
    )
    .unwrap();
    for n in 0..12u32 {
        let frame = folder.join(format!("{:05}", n + 1));
        std::fs::create_dir(&frame).unwrap();
        let mut photo = RgbImage::new(SIZE, SIZE);
        let mut labels = GrayImage::new(SIZE, SIZE);
        for y in 0..SIZE {
            for x in 0..SIZE {
                let class = ((x + n * 7) / 16 + y / 32) % 3;
                let (class, colour) = if y < 4 {
                    (255, [0, 0, 0])
                } else {
                    (
                        class as u8,
                        [[60, 160, 60], [30, 90, 200], [150, 150, 150]][class as usize],
                    )
                };
                photo.put_pixel(x, y, Rgb(colour));
                labels.put_pixel(x, y, Luma([class]));
            }
        }
        photo.save(frame.join("foto.jpg")).unwrap();
        labels.save(frame.join("classi.png")).unwrap();
        let easting = 500.0 + if n < 6 { 0.0 } else { 1000.0 } + f64::from(n % 6) * 40.0;
        std::fs::write(
            frame.join("metadata.json"),
            format!(
                r#"{{"center": {{"utm": {{"easting": {easting}, "northing": 4930500.0,
                    "epsg": 32632}}}}, "side_m": 32.0, "pixels": {SIZE}}}"#
            ),
        )
        .unwrap();
    }
    folder
}

/// The one run folder under `trainings`.
fn run_of(trainings: &Path) -> PathBuf {
    std::fs::read_dir(trainings)
        .expect("the trainings folder")
        .map(|entry| entry.expect("an entry").path())
        .find(|path| path.is_dir())
        .expect("a run folder")
}

#[test]
fn a_photo_network_trains_and_reports_every_class() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let folder = dataset(dir.path());
    let trainings = dir.path().join("trainings");

    mauro()
        .args(["net", "photo", "train"])
        .arg(&folder)
        .arg(&trainings)
        .args(["--backbone", "resnet18", "-e", "2", "-b", "3", "-c", "32"])
        .args(["-w", "1", "--split-block", "1000", "--valid-share", "0.5"])
        .assert()
        .success();

    let run = run_of(&trainings);
    for file in [
        "training.json",
        "architecture.txt",
        "classes.json",
        "best.bpk",
        "valid/2/Mean_IoU.log",
        "valid/2/IoU_water.log",
        "valid/2/IoU_buildings.log",
        "train/1/Pixel_accuracy.log",
    ] {
        assert!(run.join(file).is_file(), "no {file} in {}", run.display());
    }
    let config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(run.join("training.json")).unwrap()).unwrap();
    assert_eq!(config["classes"], 3);
    assert_eq!(config["class_weights"].as_array().unwrap().len(), 3);
    assert_eq!(config["backbone"], "resnet18");
    // 32 metres over 64 pixels.
    assert_eq!(config["ground_resolution"], 0.5);

    // The run reads a photo back: one larger than a tile, with a world file
    // saying its pixels are twice the run's, so it is resampled first.
    let photo = dir.path().join("ortho.png");
    RgbImage::from_fn(50, 35, |x, _| {
        Rgb(if x < 25 {
            [30, 90, 200]
        } else {
            [150, 150, 150]
        })
    })
    .save(&photo)
    .unwrap();
    std::fs::write(
        dir.path().join("ortho.pgw"),
        "1.0\n0\n0\n-1.0\n686000.5\n4930000.5\n",
    )
    .unwrap();
    let map = dir.path().join("simple.omap");
    let classes = dir.path().join("classes.png");
    mauro()
        .args(["net", "photo", "image-to-map"])
        .arg(&run)
        .arg(&photo)
        .arg(&map)
        .args(["--tile", "32", "--classes-image"])
        .arg(&classes)
        .assert()
        .success()
        .stdout(predicates::str::contains("ortho.pgw"))
        .stdout(predicates::str::contains("resampled to 100x70"));
    let text = std::fs::read_to_string(&map).unwrap();
    assert!(text.contains("name=\"water\""), "{text}");
    assert!(text.contains("name=\"buildings\""), "{text}");
    assert_eq!(image::open(&classes).unwrap().dimensions(), (50, 35));
}

#[test]
fn image_to_map_refuses_a_folder_which_is_not_a_photo_run() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let photo = dir.path().join("ortho.png");
    RgbImage::new(8, 8).save(&photo).unwrap();
    mauro()
        .args(["net", "photo", "image-to-map"])
        .arg(dir.path())
        .arg(&photo)
        .assert()
        .code(2)
        .stderr(predicates::str::contains("training.json"));
    mauro()
        .args(["net", "photo", "image-to-map"])
        .arg(dir.path())
        .arg(&photo)
        .args(["--tile", "64", "--overlap", "64"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("--overlap"));
}

/// The same run through `mauro job run`, as a batch script starts one: it
/// reports into a job folder the terminal interface lists, metrics and all.
#[test]
fn a_run_through_job_run_reports_into_its_job_folder() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let folder = dataset(dir.path());
    let trainings = dir.path().join("trainings");
    let jobs = dir.path().join("jobs");

    mauro()
        .env("MAURO_JOBS_DIR", &jobs)
        .args(["job", "run", "--", "net", "photo", "train"])
        .arg(&folder)
        .arg(&trainings)
        .args(["--backbone", "resnet18", "-e", "1", "-b", "3", "-c", "32"])
        .args(["-w", "1", "--split-block", "1000", "--valid-share", "0.5"])
        .assert()
        .success();

    let job = std::fs::read_dir(&jobs)
        .expect("the jobs folder")
        .map(|entry| entry.expect("an entry").path())
        .next()
        .expect("a job folder");
    let status = std::fs::read_to_string(job.join("status")).unwrap();
    assert!(status.contains("state=finished\n"), "{status}");
    assert!(status.contains("host="), "{status}");
    for file in [
        "job",
        "parameters",
        "output.log",
        "losses",
        "mean_iou",
        "class_iou",
    ] {
        let text = std::fs::read_to_string(job.join(file)).unwrap_or_default();
        assert!(!text.is_empty(), "no {file} in {}", job.display());
    }
    assert!(run_of(&trainings).join("best.bpk").is_file());
}

#[test]
fn a_crop_the_encoder_cannot_halve_is_a_usage_error() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let folder = dataset(dir.path());
    mauro()
        .args(["net", "photo", "train"])
        .arg(&folder)
        .arg(dir.path().join("trainings"))
        .args(["-c", "40"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("--crop"));
}

#[test]
fn a_folder_with_no_frames_is_refused_and_leaves_no_run() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let trainings = dir.path().join("trainings");
    mauro()
        .args(["net", "photo", "train"])
        .arg(dir.path())
        .arg(&trainings)
        .assert()
        .code(2)
        .stderr(predicates::str::contains("no frames"));
    assert!(!trainings.exists());
}

#[test]
fn backbone_weights_which_are_not_there_are_refused() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let folder = dataset(dir.path());
    mauro()
        .args(["net", "photo", "train"])
        .arg(&folder)
        .arg(dir.path().join("trainings"))
        .args(["--backbone-weights", "nowhere.safetensors"])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("nowhere.safetensors"));
}
