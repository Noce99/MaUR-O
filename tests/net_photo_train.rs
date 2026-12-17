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

/// The dataset of [`dataset`] as the newer datasets are: two photos a
/// frame, of sources `a` and `b`, listed in `metadata.json`, and
/// OpenStreetMap's classes beside the frame's own (its labels, the strip to
/// ignore being nothing there).
fn osm_dataset(into: &Path) -> PathBuf {
    let folder = dataset(into);
    for n in 0..12u32 {
        let frame = folder.join(format!("{:05}", n + 1));
        let photo = frame.join("foto.jpg");
        std::fs::copy(&photo, frame.join("foto-a.jpg")).unwrap();
        std::fs::rename(&photo, frame.join("foto-b.jpg")).unwrap();
        let mut osm = image::open(frame.join("classi.png")).unwrap().to_luma8();
        for pixel in osm.pixels_mut() {
            if pixel[0] == 255 {
                pixel[0] = 0;
            }
        }
        osm.save(frame.join("osm-classi.png")).unwrap();
        let metadata = frame.join("metadata.json");
        let mut value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&metadata).unwrap()).unwrap();
        value["photos"] = serde_json::json!([
            {"file": "foto-a.jpg", "source": "a"},
            {"file": "foto-b.jpg", "source": "b"},
        ]);
        std::fs::write(&metadata, value.to_string()).unwrap();
    }
    folder
}

/// A photo-only run, then a run with OpenStreetMap warm started from it:
/// the second validates every mode, scores OpenStreetMap as it is and
/// every source of photo; a warm start from a run of another network is
/// refused before anything is made.
#[test]
fn a_run_with_openstreetmap_warm_starts_and_scores_every_mode_and_source() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let folder = osm_dataset(dir.path());
    let common = |command: &mut Command| {
        command
            .args(["net", "photo", "train"])
            .arg(&folder)
            .args(["--backbone", "resnet18", "-e", "1", "-b", "3", "-c", "32"])
            .args(["-w", "1", "--split-block", "1000", "--valid-share", "0.5"]);
    };

    let photo_only = dir.path().join("photo_only");
    let mut command = mauro();
    common(&mut command);
    command
        .arg(&photo_only)
        .arg("--no-osm")
        .assert()
        .success()
        .stdout(predicates::str::contains("photos by source: a 12, b 12"))
        .stdout(predicates::str::contains("which the network does not read"));
    let first = run_of(&photo_only);
    assert!(!first.join("osm_baseline.json").exists());

    let with_osm = dir.path().join("with_osm");
    let mut command = mauro();
    common(&mut command);
    command
        .arg(&with_osm)
        .arg("--warm-start")
        .arg(&first)
        .args(["--source-weight", "a=2"])
        .assert()
        .success()
        .stdout(predicates::str::contains("which the network reads"))
        .stdout(predicates::str::contains("new OpenStreetMap branch"));
    let run = run_of(&with_osm);
    let config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(run.join("training.json")).unwrap()).unwrap();
    assert_eq!(config["osm"], true);
    assert_eq!(config["source_weights"]["a"], 2.0);

    // OpenStreetMap is the labels here, so copying it is perfect.
    let baseline: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(run.join("osm_baseline.json")).unwrap())
            .unwrap();
    assert_eq!(baseline["mean_iou"], 100.0);

    // Every mode has its own metrics in validation.
    let logs: Vec<String> = std::fs::read_dir(run.join("valid/1"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    for mode in ["photo+osm", "photo", "osm"] {
        assert!(
            logs.iter()
                .any(|l| l.contains(&format!("[{mode}]")) && l.contains("Mean_IoU")),
            "no mean IoU of {mode} in {logs:?}"
        );
    }

    // Each source of photo, with OpenStreetMap and without.
    let scores = std::fs::read_to_string(run.join("scores_by_source.csv")).unwrap();
    let rows: Vec<&str> = scores.lines().collect();
    assert!(rows[0].starts_with("source,mode,photos,pixel_accuracy,mean_iou,iou background"));
    for row in ["a,photo+osm,", "a,photo,", "b,photo+osm,", "b,photo,"] {
        assert!(
            rows.iter().any(|r| r.starts_with(row)),
            "no {row} in {scores}"
        );
    }

    // The run reads a photo alone, OpenStreetMap off.
    let photo = dir.path().join("ortho.png");
    RgbImage::from_fn(64, 64, |x, _| {
        Rgb(if x < 32 {
            [30, 90, 200]
        } else {
            [150, 150, 150]
        })
    })
    .save(&photo)
    .unwrap();
    mauro()
        .args(["net", "photo", "image-to-map"])
        .arg(&run)
        .arg(&photo)
        .arg(dir.path().join("simple.omap"))
        .args(["--pixel-size", "0.5"])
        .assert()
        .success();
    openstreetmap_is_read_beside_the_photo(dir.path(), &run, &first, &photo);

    // A warm start from a run of another backbone is a usage error.
    let refused = dir.path().join("refused");
    mauro()
        .args(["net", "photo", "train"])
        .arg(&folder)
        .arg(&refused)
        .args(["--backbone", "resnet34", "--warm-start"])
        .arg(&first)
        .assert()
        .code(1)
        .stderr(predicates::str::contains("backbone"));
    assert!(!refused.exists());
}

/// `mauro net photo image-to-map` with OpenStreetMap: a grid of classes as
/// it is, or a file of data drawn in the run's classes where the photo is
/// on the earth (its world file and `.prj`); each refused where what it
/// wants is missing.
fn openstreetmap_is_read_beside_the_photo(dir: &Path, run: &Path, photo_only: &Path, photo: &Path) {
    let read = |run: &Path| {
        let mut command = mauro();
        command
            .args(["net", "photo", "image-to-map"])
            .arg(run)
            .arg(photo)
            .arg(dir.join("simple.omap"));
        command
    };

    // A grid of OpenStreetMap's classes, read with the photo or alone.
    let grid = dir.join("osm-classi.png");
    GrayImage::from_fn(64, 64, |x, _| Luma([if x < 32 { 1 } else { 2 }]))
        .save(&grid)
        .unwrap();
    read(run)
        .arg("--osm-grid")
        .arg(&grid)
        .args(["--pixel-size", "0.5"])
        .assert()
        .success()
        .stdout(predicates::str::contains("reading photo+osm"));
    let shown = dir.join("osm.png");
    read(run)
        .arg("--osm-grid")
        .arg(&grid)
        .args(["--pixel-size", "0.5", "--no-photo", "--osm-image"])
        .arg(&shown)
        .assert()
        .success()
        .stdout(predicates::str::contains("reading osm"));
    assert_eq!(image::open(&shown).unwrap().dimensions(), (64, 64));
    // A grid of another size than the photo's; a photo-only run; nothing
    // to read alone.
    let small = dir.join("small.png");
    GrayImage::new(8, 8).save(&small).unwrap();
    read(run)
        .arg("--osm-grid")
        .arg(&small)
        .assert()
        .code(1)
        .stderr(predicates::str::contains("the photo's"));
    read(photo_only)
        .arg("--osm-grid")
        .arg(&grid)
        .assert()
        .code(1)
        .stderr(predicates::str::contains("trained without OpenStreetMap"));
    read(run)
        .arg("--no-photo")
        .assert()
        .code(1)
        .stderr(predicates::str::contains("--osm-grid"));

    // OpenStreetMap data: a building 10 m square, on a photo in UTM 32N.
    let place = maur_o::world_file::RasterPlace {
        world: maur_o::world_file::WorldFile {
            a: 0.5,
            d: 0.0,
            b: 0.0,
            e: -0.5,
            c: 686_000.25,
            f: 4_931_000.0 - 0.25,
        },
        crs: maur_o::world_file::Crs::Utm {
            zone: 32,
            south: false,
        },
    };
    let nodes: String = [(20.0, 20.0), (40.0, 20.0), (40.0, 40.0), (20.0, 40.0)]
        .iter()
        .enumerate()
        .map(|(i, &(x, y))| {
            let (lon, lat) = place.lon_lat((x, y));
            format!(r#"<node id="{}" lat="{lat}" lon="{lon}"/>"#, i + 1)
        })
        .collect();
    let osm = dir.join("ortho.osm");
    std::fs::write(
        &osm,
        format!(
            r#"<?xml version="1.0"?><osm version="0.6">{nodes}
            <way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
              <tag k="building" v="yes"/></way></osm>"#
        ),
    )
    .unwrap();
    // The run's classes.json says nothing of OpenStreetMap yet.
    read(run)
        .arg("--osm")
        .arg(&osm)
        .assert()
        .code(1)
        .stderr(predicates::str::contains("classes.json"));
    let classes = run.join("classes.json");
    let mut value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&classes).unwrap()).unwrap();
    value["symbol_set"] = serde_json::json!({"key": "issprom", "name": "ISSprOM 2019-2"});
    value["classes"][0]["osm"] = serde_json::json!(["building"]);
    std::fs::write(&classes, value.to_string()).unwrap();
    // No world file nor .prj yet.
    read(run)
        .arg("--osm")
        .arg(&osm)
        .assert()
        .code(1)
        .stderr(predicates::str::contains("neither a world file nor a .prj"));
    std::fs::write(
        photo.with_extension("pgw"),
        "0.5\n0\n0\n-0.5\n686000.25\n4930999.75\n",
    )
    .unwrap();
    std::fs::write(photo.with_extension("prj"), place.crs.to_wkt()).unwrap();
    let drawn = dir.join("drawn.png");
    read(run)
        .arg("--osm")
        .arg(&osm)
        .arg("--osm-image")
        .arg(&drawn)
        .assert()
        .success()
        .stdout(predicates::str::contains("UTM zone 32N"))
        .stdout(predicates::str::contains("1 ways"))
        .stdout(predicates::str::contains("reading photo+osm"));
    // Data with nothing in it is read, saying so.
    let empty = dir.join("empty.osm");
    std::fs::write(&empty, r#"<?xml version="1.0"?><osm version="0.6"></osm>"#).unwrap();
    read(run)
        .arg("--osm")
        .arg(&empty)
        .assert()
        .success()
        .stderr(predicates::str::contains("no ways nor relations"));
    // The building where it is, in its class's colour; the rest the
    // background's.
    let drawn = image::open(&drawn).unwrap().to_rgb8();
    let colour = |hex: &str| {
        let v = u32::from_str_radix(&hex[1..], 16).unwrap();
        [(v >> 16) as u8, (v >> 8) as u8, v as u8]
    };
    let building = colour(value["classes"][0]["color"].as_str().unwrap());
    let background = colour(value["background"]["color"].as_str().unwrap());
    assert_eq!(drawn.get_pixel(30, 30).0, building);
    assert_eq!(drawn.get_pixel(5, 5).0, background);
    assert_eq!(drawn.get_pixel(50, 50).0, background);
}
