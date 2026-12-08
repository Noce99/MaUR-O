//! Serves a page to try the training runs on: a map on the left, what a
//! run's network reads back out of it on the right.
//!
//! ```text
//! mauro net web [OPTIONS]
//! ```
//!
//! ```text
//! mauro net web --runs trainings --bind 0.0.0.0 --port 8080
//! ```
//!
//! The page, opened in a browser at the address it prints, is split down the
//! middle. **Import** loads a map (`.omap`, `.xmap` or `.ocd`) from the
//! browser's machine and draws it on the left; **Inference** draws it again,
//! as pixels at the density the chosen run was trained at, has `mauro net
//! image-to-map` read that picture with the run, and draws the map it wrote
//! on the right, which can then be downloaded. Both halves are vector drawings
//! (the renderer's own SVG, [`maur_o::svg`]), panned with the mouse and zoomed
//! with the wheel, and linked: a move on one side is the same move on the
//! other, so the same ground is always side by side. The run is picked on the
//! page, from every run folder under `--runs`.
//!
//! The reading is `mauro net image-to-map` itself, run as a child process
//! with this binary, its options at their defaults: what the page shows is
//! what the command line gives, and its output (the score included) is shown
//! under the right half as it comes.
//!
//! There is one map and one reading at a time, shared by every browser
//! that opens the page: importing a map replaces it for all of them. There
//! is no access control, either: whoever can reach the address can use it,
//! which `--bind` decides (`0.0.0.0`, the default, is every interface: the
//! machine's network and any VPN it is on).
//!
//! Exit codes: 0 success (never, in practice: it serves until it is
//! stopped), 1 usage error, 2 the server could not be started.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use clap::Parser;
use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server};

use maur_o::dataset::{Classes, CLASSES_FILE};
use maur_o::geometry::Rect;
use maur_o::render::{read_map_file, render_map_window, save_pixmap};
use maur_o::renderer::Renderer;
use maur_o::xml_reader::read_xml_map;

/// The page itself, every byte of it: no files beside the binary to find.
const PAGE: &str = include_str!("net_web.html");

/// The white frame around an imported map, in meters on the ground: room for
/// the network to see the map's edge as an edge.
const FRAME: f64 = 10.0;

/// The largest picture a map is drawn into for the network, in pixels.
const MAX_PIXELS: f64 = 150e6;

/// The largest map file the page may send.
const MAX_UPLOAD: usize = 256 << 20;

/// How many lines of the reading's output are kept.
const MAX_LOG: usize = 400;

#[derive(Parser)]
#[command(
    name = "web",
    version,
    about = "Serves a page to try trained runs on: import a map, see it drawn on the left and \
             what a run's network reads back out of it on the right, the two halves panned and \
             zoomed together."
)]
pub struct Args {
    /// The folder the run folders are in: every folder under it with a
    /// best.bpk and a classes.json can be picked on the page.
    #[arg(long, value_name = "DIR")]
    runs: PathBuf,

    /// The address to listen on. 0.0.0.0 is every interface, the machine's
    /// network and any VPN it is on; 127.0.0.1 is this machine alone.
    #[arg(long, value_name = "ADDRESS")]
    bind: String,

    /// The port to listen on.
    #[arg(short = 'p', long, value_name = "PORT")]
    port: u16,
}

/// The map the page imported.
struct Input {
    /// Its file, in the server's own folder.
    path: PathBuf,
    /// What it was called on the machine it came from.
    name: String,
    scale: i32,
    objects: usize,
    /// What it covers, the frame included, in mm on the paper: what the left
    /// half draws and the picture for the network covers.
    extent: Rect,
    svg: Arc<String>,
    warnings: Vec<String>,
}

/// Where the reading is.
#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Idle,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl Phase {
    fn name(self) -> &'static str {
        match self {
            Phase::Idle => "idle",
            Phase::Running => "running",
            Phase::Done => "done",
            Phase::Failed => "failed",
            Phase::Cancelled => "cancelled",
        }
    }
}

/// What the network read.
struct Output {
    /// The map `image-to-map` wrote.
    path: PathBuf,
    /// The ground it covers, in mm on its paper: the same size as the
    /// input's extent, centred on the origin.
    extent: Rect,
    svg: Arc<String>,
}

/// The one reading there is.
struct Reading {
    phase: Phase,
    /// Bumped by every import and every reading, so a page can tell a
    /// drawing it has from one it has not.
    generation: u64,
    run: String,
    started: Option<Instant>,
    log: Vec<String>,
    /// The last line was a progress bar's, which the next one draws over.
    redrawn: bool,
    child: Option<Child>,
    output: Option<Output>,
}

/// Everything the server holds.
struct State {
    runs: PathBuf,
    /// Where imports and readings are written: gone when the server is.
    work: tempfile::TempDir,
    input: Mutex<Option<Input>>,
    reading: Mutex<Reading>,
}

fn run(args: Args) -> Result<(), (ExitCode, String)> {
    let usage = |message: String| (ExitCode::from(1), format!("Error: {message}"));
    let failed = |message: String| (ExitCode::from(2), format!("Error: {message}"));
    if !args.runs.is_dir() {
        return Err(usage(format!(
            "{} is not a folder of runs",
            args.runs.display()
        )));
    }
    let address = format!("{}:{}", args.bind, args.port);
    let server =
        Server::http(&address).map_err(|e| failed(format!("cannot listen on {address}: {e}")))?;
    let work = tempfile::Builder::new()
        .prefix("mauro-net-web-")
        .tempdir()
        .map_err(|e| failed(format!("cannot make a working folder: {e}")))?;
    let state = Arc::new(State {
        runs: args.runs.clone(),
        work,
        input: Mutex::new(None),
        reading: Mutex::new(Reading {
            phase: Phase::Idle,
            generation: 0,
            run: String::new(),
            started: None,
            log: Vec::new(),
            redrawn: false,
            child: None,
            output: None,
        }),
    });

    let runs = list_runs(&state.runs);
    println!(
        "Serving {} runs of {} on http://{address}/",
        runs.len(),
        args.runs.display()
    );
    if args.bind == "0.0.0.0" || args.bind == "::" {
        if let Some(host) = hostname() {
            println!("  open http://{host}:{}/ from another machine", args.port);
        }
        println!("  or http://localhost:{}/ from this one", args.port);
    }
    println!("Stop it with Ctrl+C.");

    for request in server.incoming_requests() {
        let state = Arc::clone(&state);
        std::thread::spawn(move || handle(state, request));
    }
    Ok(())
}

/// The machine's name, for the address to print.
fn hostname() -> Option<String> {
    fs::read_to_string("/etc/hostname")
        .ok()
        .map(|name| name.trim().to_string())
        .filter(|name| !name.is_empty())
        .or_else(|| std::env::var("COMPUTERNAME").ok())
}

/// One request, answered.
fn handle(state: Arc<State>, mut request: Request) {
    let state = &state;
    let url = request.url().to_string();
    let (path, query) = url.split_once('?').unwrap_or((&url, ""));
    let path = path.to_string();
    let query = query.to_string();
    let response = match (request.method(), path.as_str()) {
        (Method::Get, "/") => text(PAGE, "text/html; charset=utf-8"),
        (Method::Get, "/api/runs") => json_response(&json!(list_runs(&state.runs))),
        (Method::Get, "/api/status") => json_response(&status(state)),
        (Method::Post, "/api/import") => {
            let name = query_value(&query, "name").unwrap_or_else(|| "map.omap".to_string());
            let mut bytes = Vec::new();
            let read = request
                .as_reader()
                .take(MAX_UPLOAD as u64 + 1)
                .read_to_end(&mut bytes);
            match read {
                Err(e) => error(400, format!("cannot read the upload: {e}")),
                Ok(_) if bytes.len() > MAX_UPLOAD => error(413, "the map is too large".into()),
                Ok(_) => match import(state, &name, &bytes) {
                    Ok(()) => json_response(&status(state)),
                    Err(e) => error(422, e),
                },
            }
        }
        (Method::Post, "/api/infer") => {
            let mut body = String::new();
            request.as_reader().read_to_string(&mut body).ok();
            let asked: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
            let run = asked["run"].as_str().unwrap_or_default().to_string();
            let density = asked["px_per_mm"].as_f64();
            match infer(state, &run, density) {
                Ok(()) => json_response(&status(state)),
                Err(e) => error(422, e),
            }
        }
        (Method::Post, "/api/cancel") => {
            cancel(state);
            json_response(&status(state))
        }
        (Method::Get, "/api/input.svg") => match &*state.input.lock().unwrap() {
            Some(input) => text(&input.svg, "image/svg+xml"),
            None => error(404, "no map imported".into()),
        },
        (Method::Get, "/api/output.svg") => match &state.reading.lock().unwrap().output {
            Some(output) => text(&output.svg, "image/svg+xml"),
            None => error(404, "nothing read yet".into()),
        },
        (Method::Get, "/api/output.omap") => {
            // The input before the reading, the order every other lock is taken in.
            let name = state
                .input
                .lock()
                .unwrap()
                .as_ref()
                .map(|input| input.name.clone())
                .unwrap_or_default();
            let reading = state.reading.lock().unwrap();
            match reading.output.as_ref().map(|o| fs::read(&o.path)) {
                Some(Ok(bytes)) => {
                    let stem = Path::new(&name)
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "map".to_string());
                    let file = format!("{stem}_{}.omap", reading.run)
                        .replace(|c: char| c == '"' || c.is_control(), "_");
                    Response::from_data(bytes)
                        .with_header(header("Content-Type", "application/xml"))
                        .with_header(header(
                            "Content-Disposition",
                            &format!("attachment; filename=\"{file}\""),
                        ))
                }
                _ => error(404, "nothing read yet".into()),
            }
        }
        (Method::Get, "/api/input.png") => match fs::read(state.work.path().join("input.png")) {
            Ok(bytes) => {
                Response::from_data(bytes).with_header(header("Content-Type", "image/png"))
            }
            Err(_) => error(404, "no picture drawn yet".into()),
        },
        _ => error(404, format!("nothing at {path}")),
    };
    request.respond(response).ok();
}

type Answer = Response<std::io::Cursor<Vec<u8>>>;

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("a valid header")
}

fn text(body: &str, content_type: &str) -> Answer {
    Response::from_string(body).with_header(header("Content-Type", content_type))
}

fn json_response(value: &Value) -> Answer {
    text(&value.to_string(), "application/json")
}

fn error(code: u16, message: String) -> Answer {
    json_response(&json!({ "error": message })).with_status_code(code)
}

/// A value of a query string, percent-decoded.
fn query_value(query: &str, key: &str) -> Option<String> {
    query.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        (k == key).then(|| percent_decode(v))
    })
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
                match hex.and_then(|hex| u8::from_str_radix(hex, 16).ok()) {
                    Some(byte) => {
                        out.push(byte);
                        i += 3;
                        continue;
                    }
                    None => out.push(b'%'),
                }
            }
            b'+' => out.push(b' '),
            byte => out.push(byte),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A run the page can pick.
#[derive(serde::Serialize)]
struct RunInfo {
    name: String,
    /// `unet` or `tree`.
    kind: &'static str,
    classes: usize,
    lines: usize,
    points: usize,
    symbol_set: Option<String>,
    /// The density its dataset was drawn at, in pixels to a mm of paper, and
    /// the range it was drawn over where it was a range.
    px_per_mm: f64,
    px_per_mm_range: Option<(f64, f64)>,
    /// The last validated epoch's metrics: name and value.
    metrics: Vec<(String, f64)>,
    epoch: Option<u32>,
}

/// Every run folder under `root` a reading can be made with, newest first.
fn list_runs(root: &Path) -> Vec<RunInfo> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut runs: Vec<(std::time::SystemTime, RunInfo)> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let dir = entry.path();
            let tree = dir.join("tree.json").is_file();
            if !dir.join("best.bpk").is_file() && !tree {
                return None;
            }
            let notes = Classes::read(&dir.join(CLASSES_FILE)).ok()?;
            // A density is pixels to a mm of paper, which needs the scale of
            // the symbol set the dataset was drawn with.
            let set_scale = notes
                .symbol_set
                .as_ref()
                .and_then(|set| read_xml_map(&dir.join(set)).ok())
                .map(|(map, _)| map.scale_denominator)?;
            let per_mm = |px_per_m: f64| px_per_m * set_scale as f64 / 1000.0;
            let (metrics, epoch) = last_metrics(&dir);
            let modified = entry.metadata().and_then(|m| m.modified()).ok()?;
            Some((
                modified,
                RunInfo {
                    name: entry.file_name().to_string_lossy().into_owned(),
                    kind: if tree { "tree" } else { "unet" },
                    classes: notes.classes,
                    lines: notes.lines,
                    points: notes.points,
                    symbol_set: notes.symbol_set.clone(),
                    px_per_mm: per_mm(notes.resolution),
                    px_per_mm_range: notes
                        .resolution_range
                        .map(|(low, high)| (per_mm(low), per_mm(high))),
                    metrics,
                    epoch,
                },
            ))
        })
        .collect();
    runs.sort_by_key(|run| std::cmp::Reverse(run.0));
    runs.into_iter().map(|(_, run)| run).collect()
}

/// The metrics of a run's last validated epoch: each `valid/<epoch>/<name>.log`
/// is a line of `value,items` per batch, averaged by items.
fn last_metrics(run: &Path) -> (Vec<(String, f64)>, Option<u32>) {
    let valid = run.join("valid");
    let Some(epoch) = fs::read_dir(&valid).ok().and_then(|entries| {
        entries
            .filter_map(Result::ok)
            .filter_map(|e| e.file_name().to_string_lossy().parse::<u32>().ok())
            .max()
    }) else {
        return (Vec::new(), None);
    };
    let Ok(files) = fs::read_dir(valid.join(epoch.to_string())) else {
        return (Vec::new(), Some(epoch));
    };
    let mut metrics: Vec<(String, f64)> = files
        .filter_map(Result::ok)
        .filter_map(|file| {
            let path = file.path();
            let name = path.file_stem()?.to_string_lossy().replace('_', " ");
            let text = fs::read_to_string(&path).ok()?;
            let (mut sum, mut weight) = (0.0, 0.0);
            for line in text.lines() {
                let mut parts = line.split(',');
                let value: f64 = parts.next()?.trim().parse().ok()?;
                let items: f64 = parts
                    .next()
                    .and_then(|n| n.trim().parse().ok())
                    .unwrap_or(1.0);
                sum += value * items;
                weight += items;
            }
            (weight > 0.0).then(|| (name, sum / weight))
        })
        .collect();
    metrics.sort_by(|a, b| a.0.cmp(&b.0));
    (metrics, Some(epoch))
}

/// What the page needs to know to draw itself.
fn status(state: &State) -> Value {
    let input = state.input.lock().unwrap();
    let reading = state.reading.lock().unwrap();
    let rect = |r: &Rect| json!([r.left(), r.top(), r.width(), r.height()]);
    json!({
        "generation": reading.generation,
        "input": input.as_ref().map(|input| json!({
            "name": input.name,
            "scale": input.scale,
            "objects": input.objects,
            "extent": rect(&input.extent),
            "warnings": input.warnings,
        })),
        "phase": reading.phase.name(),
        "run": reading.run,
        "elapsed": reading.started.map(|t| t.elapsed().as_secs_f64()),
        "log": reading.log,
        "output": reading.output.as_ref().map(|o| json!({ "extent": rect(&o.extent) })),
    })
}

/// Takes in the map the page sent: keeps it, and draws it.
fn import(state: &State, name: &str, bytes: &[u8]) -> Result<(), String> {
    let name = Path::new(name)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "map.omap".to_string());
    let extension = Path::new(&name)
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .filter(|e| ["omap", "xmap", "ocd"].contains(&e.as_str()))
        .unwrap_or_else(|| "omap".to_string());
    cancel(state);
    let path = state.work.path().join(format!("input.{extension}"));
    fs::write(&path, bytes).map_err(|e| format!("cannot keep the map: {e}"))?;
    let (map, warnings) = read_map_file(&path).map_err(|e| format!("cannot read {name}: {e}"))?;
    let renderer = Renderer::new(&map);
    let frame = FRAME * 1000.0 / map.scale_denominator as f64;
    let extent = renderer.extent().adjusted(-frame, -frame, frame, frame);
    if !(extent.width() > 0.0 && extent.height() > 0.0) {
        return Err(format!("{name} draws nothing"));
    }
    let svg = renderer.to_svg(Some(extent), &[]);
    let objects = maur_o::stats::stats(&map).object_count;
    println!(
        "imported {name}: 1:{}, {objects} objects, {:.0}x{:.0} mm",
        map.scale_denominator,
        extent.width(),
        extent.height()
    );
    let mut input = state.input.lock().unwrap();
    let mut reading = state.reading.lock().unwrap();
    *input = Some(Input {
        path,
        name,
        scale: map.scale_denominator,
        objects,
        extent,
        svg: Arc::new(svg),
        warnings,
    });
    reading.generation += 1;
    reading.phase = Phase::Idle;
    reading.output = None;
    reading.log.clear();
    reading.run.clear();
    reading.started = None;
    Ok(())
}

/// Starts reading the imported map with `run`, the picture drawn at
/// `density` pixels to a mm of paper (the run's own where none is given).
fn infer(state: &Arc<State>, run: &str, density: Option<f64>) -> Result<(), String> {
    let runs = list_runs(&state.runs);
    let info = runs
        .iter()
        .find(|r| r.name == run)
        .ok_or_else(|| format!("there is no run {run:?} under {}", state.runs.display()))?;
    let density = density.unwrap_or(info.px_per_mm);
    if !(density.is_finite() && density > 0.0) {
        return Err(format!("{density} is not a density"));
    }
    let (input_path, extent, scale) = {
        let input = state.input.lock().unwrap();
        let input = input.as_ref().ok_or("import a map first")?;
        (input.path.clone(), input.extent, input.scale)
    };
    let pixels = extent.width() * density * extent.height() * density;
    if pixels > MAX_PIXELS {
        return Err(format!(
            "at {density} px/mm the map is {:.0} million pixels, more than the {:.0} million a \
             reading is allowed: lower the density",
            pixels / 1e6,
            MAX_PIXELS / 1e6
        ));
    }
    {
        let mut reading = state.reading.lock().unwrap();
        if reading.phase == Phase::Running {
            return Err("a reading is already going".to_string());
        }
        reading.phase = Phase::Running;
        reading.generation += 1;
        reading.run = run.to_string();
        reading.started = Some(Instant::now());
        reading.log = vec![format!(
            "drawing the map at {density:.3} px/mm ({:.0}x{:.0} pixels)…",
            extent.width() * density,
            extent.height() * density
        )];
        reading.redrawn = false;
        reading.output = None;
    }
    let state_dir = state.work.path().to_path_buf();
    let run_dir = state.runs.join(run);
    let state = Arc::clone(state);
    std::thread::spawn(move || {
        let result = read(
            &state,
            &state_dir,
            &run_dir,
            &input_path,
            extent,
            scale,
            density,
        );
        let mut reading = state.reading.lock().unwrap();
        reading.child = None;
        match result {
            Ok(output) => {
                if reading.phase == Phase::Running {
                    reading.phase = Phase::Done;
                    reading.output = Some(output);
                }
            }
            Err(e) => {
                if reading.phase == Phase::Running {
                    reading.phase = Phase::Failed;
                    reading.log.push(format!("Error: {e}"));
                }
            }
        }
        reading.generation += 1;
    });
    Ok(())
}

/// The reading itself: the picture, `image-to-map`, and the map it wrote
/// drawn as SVG.
#[allow(clippy::too_many_arguments)]
fn read(
    state: &Arc<State>,
    dir: &Path,
    run: &Path,
    input: &Path,
    extent: Rect,
    scale: i32,
    density: f64,
) -> Result<Output, String> {
    // Pixels to the meter of the map's own ground.
    let resolution = density * 1000.0 / scale as f64;
    let drawing =
        render_map_window(input, resolution, 0.0, Some(extent)).map_err(|e| e.to_string())?;
    let picture = dir.join("input.png");
    save_pixmap(&drawing.pixmap, &picture)?;
    let (width, height) = (drawing.pixmap.width(), drawing.pixmap.height());
    let omap = dir.join("output.omap");
    fs::remove_file(&omap).ok();
    let exe = std::env::current_exe().map_err(|e| format!("cannot find mauro itself: {e}"))?;
    let mut command = Command::new(exe);
    command
        .args(["net", "image-to-map"])
        .arg(run)
        .arg(&picture)
        .arg(&omap)
        .args(["--resolution", &resolution.to_string()])
        .args(["--scale", &scale.to_string()])
        .env(maur_o::progress::LIVE_ENV, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|e| format!("cannot start image-to-map: {e}"))?;
    let readers: Vec<_> = [
        child
            .stdout
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>),
        child
            .stderr
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>),
    ]
    .into_iter()
    .flatten()
    .map(|stream| {
        let state = Arc::clone(state);
        std::thread::spawn(move || follow(&state, stream))
    })
    .collect();
    {
        let mut reading = state.reading.lock().unwrap();
        reading.log.push(format!(
            "mauro net image-to-map {} input.png output.omap --resolution {resolution} --scale {scale}",
            run.display()
        ));
        if reading.phase != Phase::Running {
            child.kill().ok();
        }
        reading.child = Some(child);
    }
    for reader in readers {
        reader.join().ok();
    }
    let exit = loop {
        let mut reading = state.reading.lock().unwrap();
        match reading.child.as_mut().map(Child::try_wait) {
            Some(Ok(Some(exit))) => break Some(exit),
            Some(Ok(None)) => {}
            Some(Err(e)) => return Err(e.to_string()),
            None => break None,
        }
        drop(reading);
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    match exit {
        Some(exit) if exit.success() => {}
        Some(exit) => return Err(format!("image-to-map ended with {exit}")),
        None => return Err("stopped".to_string()),
    }
    let (map, _) = read_map_file(&omap)?;
    // The ground `image-to-map` placed the map over: the picture's own size,
    // centred on the origin, in mm of the paper at the input's scale.
    let (w, h) = (width as f64 / density, height as f64 / density);
    let ground = Rect::from_ltrb(-w / 2.0, -h / 2.0, w / 2.0, h / 2.0);
    let svg = Renderer::new(&map).to_svg(Some(ground), &[]);
    Ok(Output {
        path: omap,
        extent: ground,
        svg: Arc::new(svg),
    })
}

/// Copies a child's stream into the log, a progress bar's redraws over the
/// line before.
fn follow(state: &State, mut stream: Box<dyn Read + Send>) {
    let mut buffer = [0u8; 4096];
    let mut line = Vec::new();
    loop {
        let n = match stream.read(&mut buffer) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        for &byte in &buffer[..n] {
            match byte {
                b'\n' | b'\r' => {
                    let text = String::from_utf8_lossy(&line).into_owned();
                    line.clear();
                    let mut reading = state.reading.lock().unwrap();
                    if reading.redrawn {
                        reading.log.pop();
                    }
                    if !(text.is_empty() && byte == b'\n' && reading.redrawn) {
                        reading.log.push(text);
                    }
                    reading.redrawn = byte == b'\r';
                    let excess = reading.log.len().saturating_sub(MAX_LOG);
                    reading.log.drain(..excess);
                }
                byte => line.push(byte),
            }
        }
    }
    if !line.is_empty() {
        let mut reading = state.reading.lock().unwrap();
        reading
            .log
            .push(String::from_utf8_lossy(&line).into_owned());
    }
}

/// Stops the reading going, if one is.
fn cancel(state: &State) {
    let mut reading = state.reading.lock().unwrap();
    if reading.phase == Phase::Running {
        reading.phase = Phase::Cancelled;
        reading.log.push("cancelled".to_string());
        reading.generation += 1;
        if let Some(child) = reading.child.as_mut() {
            child.kill().ok();
        }
    }
}

/// What an exit code of this subcommand means, as the module's own
/// documentation lists them.
pub fn exit_meaning(code: i32) -> Option<&'static str> {
    Some(match code {
        0 => "success",
        1 => "usage error",
        2 => "the server could not be started",
        _ => return None,
    })
}

/// Runs `mauro net web`.
pub fn main(args: Args) -> ExitCode {
    match run(args) {
        Ok(()) => ExitCode::from(0),
        Err((code, message)) => {
            eprintln!("{message}");
            code
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_query_value_is_decoded() {
        assert_eq!(
            query_value("x=1&name=my%20map+2.omap", "name").as_deref(),
            Some("my map 2.omap")
        );
        assert_eq!(query_value("name=100%", "name").as_deref(), Some("100%"));
        assert_eq!(query_value("x=1", "name"), None);
    }

    #[test]
    fn the_metrics_are_averaged_by_items() {
        let dir = tempfile::tempdir().unwrap();
        let epoch = dir.path().join("valid/7");
        fs::create_dir_all(&epoch).unwrap();
        fs::create_dir_all(dir.path().join("valid/3")).unwrap();
        fs::write(epoch.join("Pixel_accuracy.log"), "90,1\n100,3\n").unwrap();
        let (metrics, at) = last_metrics(dir.path());
        assert_eq!(at, Some(7));
        assert_eq!(metrics, vec![("Pixel accuracy".to_string(), 97.5)]);
    }
}
