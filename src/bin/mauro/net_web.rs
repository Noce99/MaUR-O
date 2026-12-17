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
//! # The queue
//!
//! The readings asked for are a queue, read one at a time in the order they
//! were asked for: a second Inference, from this browser or another, waits
//! for the one before it rather than being refused. Each keeps its own copy
//! of the map it was asked about, so importing another map meanwhile changes
//! nothing about the readings already waiting. The page shows the latest
//! reading of the map it shows, where it is in the queue and how far through
//! the network it is. Started as a job, the server also writes the queue to
//! [`QUEUE_FILE`] in the job's folder, which is what the terminal
//! interface's screen of the job draws.
//!
//! The map on the page is shared by every browser that opens it: importing a
//! map replaces it for all of them. There is no access control, either:
//! whoever can reach the address can use it, which `--bind` decides
//! (`0.0.0.0`, the default, is every interface: the machine's network and
//! any VPN it is on).
//!
//! Started from the terminal interface it is a job, like a training: it
//! goes on with the interface closed, is listed under the jobs panel's
//! *Servers* tab, and is stopped from there.
//!
//! Exit codes: 0 success (never, in practice: it serves until it is
//! stopped), 1 usage error, 2 the server could not be started.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use clap::Parser;
use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server};

use maur_o::dataset::{Classes, CLASSES_FILE};
use maur_o::geometry::Rect;
use maur_o::net::monitor::{Monitor, JOB_DIR_ENV};
use maur_o::net::predict::PROGRESS_TILES;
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

/// How many lines of a reading's output are kept.
const MAX_LOG: usize = 400;

/// How many readings that are over are remembered, their maps with them.
const KEEP_DONE: usize = 30;

/// How often the queue file is written at most while a reading's progress
/// is all that changed.
const QUEUE_EVERY: Duration = Duration::from_millis(300);

/// The file in a job's folder the queue is written to, one reading a line.
pub const QUEUE_FILE: &str = "queue";

#[derive(Parser)]
#[command(
    name = "web",
    version,
    about = "Serves a page to try trained runs on: import a map, see it drawn on the left and \
             what a run's network reads back out of it on the right, the two halves panned and \
             zoomed together. Readings asked for wait in a queue."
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

/// A map the page imported.
struct Input {
    /// Which import it was, from 1.
    id: u64,
    /// Its file, in the server's own folder, kept for as long as a reading
    /// may want it.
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

/// Where a reading is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Phase {
    /// Waiting for the readings before it.
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl Phase {
    /// The word the page and the queue file use.
    pub fn name(self) -> &'static str {
        match self {
            Phase::Queued => "queued",
            Phase::Running => "running",
            Phase::Done => "done",
            Phase::Failed => "failed",
            Phase::Cancelled => "cancelled",
        }
    }

    fn from_name(word: &str) -> Option<Phase> {
        Some(match word {
            "queued" => Phase::Queued,
            "running" => Phase::Running,
            "done" => Phase::Done,
            "failed" => Phase::Failed,
            "cancelled" => Phase::Cancelled,
            _ => return None,
        })
    }

    /// Whether the reading is over, one way or another.
    pub fn over(self) -> bool {
        matches!(self, Phase::Done | Phase::Failed | Phase::Cancelled)
    }
}

/// How far through itself a reading is: the stage it is at, and how far
/// through the whole of it that puts it, where that can be told.
#[derive(Clone, Debug, PartialEq)]
struct Stage {
    name: String,
    /// From 0 to 1, over the whole reading.
    fraction: f64,
}

impl Stage {
    fn at(name: &str, fraction: f64) -> Stage {
        Stage {
            name: name.to_string(),
            fraction,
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

/// One reading asked for.
struct Task {
    id: u64,
    /// The import it reads, and what that import was called.
    input: u64,
    name: String,
    /// The map file it reads, and what of it.
    path: PathBuf,
    extent: Rect,
    scale: i32,
    run: String,
    density: f64,
    /// Who asked: the address the request came from.
    from: String,
    phase: Phase,
    stage: Stage,
    queued: Instant,
    started: Option<Instant>,
    ended: Option<Instant>,
    log: Vec<String>,
    /// The last line was a progress bar's, which the next one draws over.
    redrawn: bool,
    output: Option<Output>,
}

impl Task {
    /// How long it has been going, or went; how long it has waited, while it
    /// waits.
    fn elapsed(&self) -> f64 {
        match (self.started, self.ended) {
            (Some(started), Some(ended)) => (ended - started).as_secs_f64(),
            (Some(started), None) => started.elapsed().as_secs_f64(),
            (None, Some(ended)) => (ended - self.queued).as_secs_f64(),
            (None, None) => self.queued.elapsed().as_secs_f64(),
        }
    }

    fn push_log(&mut self, line: String) {
        self.log.push(line);
        let excess = self.log.len().saturating_sub(MAX_LOG);
        self.log.drain(..excess);
    }
}

/// The readings: waiting, going, and the latest that are over.
struct Queue {
    tasks: Vec<Task>,
    next: u64,
    /// The child reading the running task, to be killed on a cancel.
    child: Option<Child>,
    /// Bumped by every change but progress, so a page can tell a drawing it
    /// has from one it has not.
    generation: u64,
    /// When the queue file was last written.
    written: Option<Instant>,
}

impl Queue {
    fn task(&mut self, id: u64) -> Option<&mut Task> {
        self.tasks.iter_mut().find(|t| t.id == id)
    }

    /// How many readings are ahead of `id` in the queue.
    fn ahead(&self, id: u64) -> usize {
        self.tasks
            .iter()
            .filter(|t| t.id < id && matches!(t.phase, Phase::Queued | Phase::Running))
            .count()
    }
}

/// Everything the server holds.
struct State {
    runs: PathBuf,
    /// Where imports and readings are written: gone when the server is.
    work: tempfile::TempDir,
    input: Mutex<Option<Input>>,
    imports: Mutex<u64>,
    queue: Mutex<Queue>,
    /// Woken when a reading is queued, or the server is stopping.
    wake: Condvar,
    stopping: AtomicBool,
    /// The job's folder, where the server runs as a job.
    job: Option<PathBuf>,
}

fn run(args: Args, monitor: Option<&Monitor>) -> Result<(), (ExitCode, String)> {
    let usage = |message: String| (ExitCode::from(1), format!("Error: {message}"));
    let failed = |message: String| (ExitCode::from(2), format!("Error: {message}"));
    if !args.runs.is_dir() {
        return Err(usage(format!(
            "{} is not a folder of runs",
            args.runs.display()
        )));
    }
    let address = format!("{}:{}", args.bind, args.port);
    let server = Arc::new(
        Server::http(&address).map_err(|e| failed(format!("cannot listen on {address}: {e}")))?,
    );
    let work = tempfile::Builder::new()
        .prefix("mauro-net-web-")
        .tempdir()
        .map_err(|e| failed(format!("cannot make a working folder: {e}")))?;
    let state = Arc::new(State {
        runs: args.runs.clone(),
        work,
        input: Mutex::new(None),
        imports: Mutex::new(0),
        queue: Mutex::new(Queue {
            tasks: Vec::new(),
            next: 1,
            child: None,
            generation: 0,
            written: None,
        }),
        wake: Condvar::new(),
        stopping: AtomicBool::new(false),
        job: monitor
            .and(std::env::var_os(JOB_DIR_ENV))
            .map(PathBuf::from),
    });
    publish(&state, &mut state.queue.lock().unwrap(), true);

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
    match monitor {
        // A job: it is going once it listens, and a stop asked from the
        // job's folder lets the loop below go.
        Some(monitor) => {
            monitor.report(0, 0, 0, 0, 0);
            let server = Arc::clone(&server);
            monitor.watch_with(move || server.unblock());
            println!("Stop it from the terminal interface's jobs list.");
        }
        None => println!("Stop it with Ctrl+C."),
    }

    let worker = {
        let state = Arc::clone(&state);
        std::thread::spawn(move || work_through(&state))
    };
    for request in server.incoming_requests() {
        let state = Arc::clone(&state);
        std::thread::spawn(move || handle(state, request));
    }
    // A reading under way is a child process of its own, which would
    // otherwise outlive the server.
    state.stopping.store(true, Ordering::SeqCst);
    {
        let mut queue = state.queue.lock().unwrap();
        for task in &mut queue.tasks {
            if !task.phase.over() {
                task.phase = Phase::Cancelled;
            }
        }
        if let Some(child) = queue.child.as_mut() {
            child.kill().ok();
        }
        publish(&state, &mut queue, true);
    }
    state.wake.notify_all();
    worker.join().ok();
    println!("Stopped.");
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
    let task_id = query_value(&query, "task").and_then(|id| id.parse::<u64>().ok());
    let from = request
        .remote_addr()
        .map(|address| address.ip().to_string())
        .unwrap_or_default();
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
            match enqueue(state, &run, density, &from) {
                Ok(_) => json_response(&status(state)),
                Err(e) => error(422, e),
            }
        }
        (Method::Post, "/api/cancel") => match task_id {
            Some(id) => {
                cancel(state, id);
                json_response(&status(state))
            }
            None => error(400, "which reading?".into()),
        },
        (Method::Get, "/api/input.svg") => match &*state.input.lock().unwrap() {
            Some(input) => text(&input.svg, "image/svg+xml"),
            None => error(404, "no map imported".into()),
        },
        (Method::Get, "/api/output.svg") => {
            let mut queue = state.queue.lock().unwrap();
            match task_id
                .and_then(|id| queue.task(id))
                .and_then(|t| t.output.as_ref())
            {
                Some(output) => text(&output.svg, "image/svg+xml"),
                None => error(404, "no such reading".into()),
            }
        }
        (Method::Get, "/api/output.omap") => {
            let mut queue = state.queue.lock().unwrap();
            let found = task_id.and_then(|id| queue.task(id)).and_then(|task| {
                let bytes = fs::read(&task.output.as_ref()?.path).ok()?;
                let stem = Path::new(&task.name)
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "map".to_string());
                Some((bytes, format!("{stem}_{}.omap", task.run)))
            });
            match found {
                Some((bytes, file)) => {
                    let file = file.replace(|c: char| c == '"' || c.is_control(), "_");
                    Response::from_data(bytes)
                        .with_header(header("Content-Type", "application/xml"))
                        .with_header(header(
                            "Content-Disposition",
                            &format!("attachment; filename=\"{file}\""),
                        ))
                }
                None => error(404, "no such reading".into()),
            }
        }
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

/// What the page needs to know to draw itself: the map it shows, every
/// reading in the queue and the latest that are over, and in full the
/// latest reading of the map it shows.
fn status(state: &State) -> Value {
    let input = state.input.lock().unwrap();
    let queue = state.queue.lock().unwrap();
    let rect = |r: &Rect| json!([r.left(), r.top(), r.width(), r.height()]);
    let summary = |task: &Task| {
        json!({
            "id": task.id,
            "input": task.input,
            "name": task.name,
            "run": task.run,
            "density": task.density,
            "from": task.from,
            "phase": task.phase.name(),
            "stage": task.stage.name,
            "fraction": task.stage.fraction,
            "ahead": queue.ahead(task.id),
            "elapsed": task.elapsed(),
        })
    };
    // The latest reading of the map on the page, passing over one cancelled
    // where there is another to show.
    let shown = input.as_ref().and_then(|input| {
        let of_it = || queue.tasks.iter().filter(|t| t.input == input.id);
        of_it()
            .filter(|t| t.phase != Phase::Cancelled)
            .max_by_key(|t| t.id)
            .or_else(|| of_it().max_by_key(|t| t.id))
    });
    json!({
        "generation": queue.generation,
        "input": input.as_ref().map(|input| json!({
            "id": input.id,
            "name": input.name,
            "scale": input.scale,
            "objects": input.objects,
            "extent": rect(&input.extent),
            "warnings": input.warnings,
        })),
        "tasks": queue.tasks.iter().map(summary).collect::<Vec<_>>(),
        "shown": shown.map(|task| {
            let mut value = summary(task);
            value["log"] = json!(task.log);
            value["output"] = json!(task.output.as_ref().map(|o| rect(&o.extent)));
            value
        }),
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
    let id = {
        let mut imports = state.imports.lock().unwrap();
        *imports += 1;
        *imports
    };
    let path = state.work.path().join(format!("input-{id}.{extension}"));
    fs::write(&path, bytes).map_err(|e| format!("cannot keep the map: {e}"))?;
    let read = read_map_file(&path).map_err(|e| format!("cannot read {name}: {e}"));
    let (map, warnings) = match read {
        Ok(read) => read,
        Err(e) => {
            fs::remove_file(&path).ok();
            return Err(e);
        }
    };
    let renderer = Renderer::new(&map);
    let frame = FRAME * 1000.0 / map.scale_denominator as f64;
    let extent = renderer.extent().adjusted(-frame, -frame, frame, frame);
    if !(extent.width() > 0.0 && extent.height() > 0.0) {
        fs::remove_file(&path).ok();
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
    let mut queue = state.queue.lock().unwrap();
    // The map shown before goes, unless a reading still wants it.
    if let Some(old) = input.take() {
        if !queue.tasks.iter().any(|t| t.input == old.id) {
            fs::remove_file(&old.path).ok();
        }
    }
    *input = Some(Input {
        id,
        path,
        name,
        scale: map.scale_denominator,
        objects,
        extent,
        svg: Arc::new(svg),
        warnings,
    });
    queue.generation += 1;
    Ok(())
}

/// Queues a reading of the map on the page with `run`, the picture drawn at
/// `density` pixels to a mm of paper (the run's own where none is given).
fn enqueue(state: &State, run: &str, density: Option<f64>, from: &str) -> Result<u64, String> {
    let runs = list_runs(&state.runs);
    let info = runs
        .iter()
        .find(|r| r.name == run)
        .ok_or_else(|| format!("there is no run {run:?} under {}", state.runs.display()))?;
    let density = density.unwrap_or(info.px_per_mm);
    if !(density.is_finite() && density > 0.0) {
        return Err(format!("{density} is not a density"));
    }
    let input = state.input.lock().unwrap();
    let input = input.as_ref().ok_or("import a map first")?;
    let pixels = input.extent.width() * density * input.extent.height() * density;
    if pixels > MAX_PIXELS {
        return Err(format!(
            "at {density} px/mm the map is {:.0} million pixels, more than the {:.0} million a \
             reading is allowed: lower the density",
            pixels / 1e6,
            MAX_PIXELS / 1e6
        ));
    }
    let mut queue = state.queue.lock().unwrap();
    let id = queue.next;
    queue.next += 1;
    queue.tasks.push(Task {
        id,
        input: input.id,
        name: input.name.clone(),
        path: input.path.clone(),
        extent: input.extent,
        scale: input.scale,
        run: run.to_string(),
        density,
        from: from.to_string(),
        phase: Phase::Queued,
        stage: Stage::at("waiting", 0.0),
        queued: Instant::now(),
        started: None,
        ended: None,
        log: Vec::new(),
        redrawn: false,
        output: None,
    });
    let ahead = queue.ahead(id);
    println!(
        "#{id} queued: {} with {run} at {density} px/mm, from {from}, {ahead} ahead",
        input.name
    );
    publish(state, &mut queue, true);
    drop(queue);
    state.wake.notify_all();
    Ok(id)
}

/// The worker: the readings in the order they were asked for, one at a time,
/// until the server stops.
fn work_through(state: &Arc<State>) {
    loop {
        let id = {
            let mut queue = state.queue.lock().unwrap();
            loop {
                if state.stopping.load(Ordering::SeqCst) {
                    return;
                }
                if let Some(task) = queue.tasks.iter_mut().find(|t| t.phase == Phase::Queued) {
                    task.phase = Phase::Running;
                    task.started = Some(Instant::now());
                    task.stage = Stage::at("drawing the map", 0.0);
                    let id = task.id;
                    publish(state, &mut queue, true);
                    break id;
                }
                queue = state.wake.wait(queue).unwrap();
            }
        };
        println!("#{id} reading");
        let result = read(state, id);
        let mut queue = state.queue.lock().unwrap();
        queue.child = None;
        let Some(task) = queue.task(id) else {
            continue;
        };
        task.ended = Some(Instant::now());
        let elapsed = task.elapsed();
        match result {
            Ok(output) if task.phase == Phase::Running => {
                task.phase = Phase::Done;
                task.stage = Stage::at("done", 1.0);
                task.output = Some(output);
                println!("#{id} read in {elapsed:.0} s");
            }
            Err(e) if task.phase == Phase::Running => {
                task.phase = Phase::Failed;
                task.stage.name = "failed".to_string();
                task.push_log(format!("Error: {e}"));
                println!("#{id} failed after {elapsed:.0} s: {e}");
            }
            // Cancelled on the way.
            _ => println!("#{id} cancelled after {elapsed:.0} s"),
        }
        forget_old(state, &mut queue);
        publish(state, &mut queue, true);
    }
}

/// Forgets the readings over and done with past the latest [`KEEP_DONE`],
/// their files with them.
fn forget_old(state: &State, queue: &mut MutexGuard<Queue>) {
    let mut over: Vec<u64> = queue
        .tasks
        .iter()
        .filter(|t| t.phase.over())
        .map(|t| t.id)
        .collect();
    over.sort_unstable_by(|a, b| b.cmp(a));
    let shown = state
        .input
        .try_lock()
        .ok()
        .and_then(|i| i.as_ref().map(|i| i.id));
    for id in over.into_iter().skip(KEEP_DONE) {
        let Some(at) = queue.tasks.iter().position(|t| t.id == id) else {
            continue;
        };
        let task = queue.tasks.remove(at);
        if let Some(output) = &task.output {
            fs::remove_file(&output.path).ok();
        }
        let wanted = shown == Some(task.input) || queue.tasks.iter().any(|t| t.input == task.input);
        if !wanted {
            fs::remove_file(&task.path).ok();
        }
    }
}

/// The reading itself: the picture, `image-to-map`, and the map it wrote
/// drawn as SVG.
fn read(state: &Arc<State>, id: u64) -> Result<Output, String> {
    let (input, extent, scale, density, run) = {
        let mut queue = state.queue.lock().unwrap();
        let task = queue.task(id).ok_or("forgotten")?;
        (
            task.path.clone(),
            task.extent,
            task.scale,
            task.density,
            state.runs.join(&task.run),
        )
    };
    // Pixels to the meter of the map's own ground.
    let resolution = density * 1000.0 / scale as f64;
    let dir = state.work.path();
    let drawing =
        render_map_window(&input, resolution, 0.0, Some(extent)).map_err(|e| e.to_string())?;
    let picture = dir.join(format!("picture-{id}.png"));
    save_pixmap(&drawing.pixmap, &picture)?;
    let (width, height) = (drawing.pixmap.width(), drawing.pixmap.height());
    drop(drawing);
    let omap = dir.join(format!("output-{id}.omap"));
    let exe = std::env::current_exe().map_err(|e| format!("cannot find mauro itself: {e}"))?;
    let mut command = Command::new(exe);
    command
        .args(["net", "image-to-map"])
        .arg(&run)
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
        std::thread::spawn(move || follow(&state, id, stream))
    })
    .collect();
    {
        let mut queue = state.queue.lock().unwrap();
        let cancelled = match queue.task(id) {
            Some(task) => {
                task.push_log(format!(
                    "{width}x{height} pixels at {density:.3} px/mm; mauro net image-to-map {} \
                     … --resolution {resolution} --scale {scale}",
                    run.display()
                ));
                task.stage = Stage::at("starting the network", 0.05);
                task.phase != Phase::Running
            }
            None => true,
        };
        if cancelled {
            child.kill().ok();
        }
        queue.child = Some(child);
        publish(state, &mut queue, false);
    }
    for reader in readers {
        reader.join().ok();
    }
    let exit = loop {
        let mut queue = state.queue.lock().unwrap();
        match queue.child.as_mut().map(Child::try_wait) {
            Some(Ok(Some(exit))) => break Some(exit),
            Some(Ok(None)) => {}
            Some(Err(e)) => return Err(e.to_string()),
            None => break None,
        }
        drop(queue);
        std::thread::sleep(Duration::from_millis(50));
    };
    fs::remove_file(&picture).ok();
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

/// A progress bar's line, as [`maur_o::progress`] draws it: its label, and
/// how far through it is, from 0 to 1.
fn bar_of(line: &str) -> Option<(&str, f64)> {
    let (before, _) = line.split_once("%|")?;
    let (label, percent) = before.rsplit_once(':')?;
    let percent: f64 = percent.trim().parse().ok()?;
    Some((label.trim(), (percent / 100.0).clamp(0.0, 1.0)))
}

/// Where a reading is, from a line of its output: the tiles' bar is most of
/// the time a reading takes; what follows it, the vectorizing and the
/// drawing back, the rest.
fn stage_of(line: &str) -> Option<Stage> {
    if let Some((label, fraction)) = bar_of(line) {
        return Some(if label == PROGRESS_TILES && fraction < 1.0 {
            Stage::at(PROGRESS_TILES, 0.05 + 0.8 * fraction)
        } else if label == PROGRESS_TILES {
            Stage::at("making the map", 0.85)
        } else {
            Stage::at(label, 0.85)
        });
    }
    if line.contains("drawn again against") {
        return Some(Stage::at("scoring", 0.97));
    }
    None
}

/// Copies a child's stream into its reading's log, a progress bar's redraws
/// over the line before, and follows the reading's stage through it.
fn follow(state: &State, id: u64, mut stream: Box<dyn Read + Send>) {
    let mut buffer = [0u8; 4096];
    let mut line = Vec::new();
    let take = |text: String, redraw: bool| {
        let mut queue = state.queue.lock().unwrap();
        let Some(task) = queue.task(id) else {
            return;
        };
        if task.redrawn {
            task.log.pop();
        }
        if !(text.is_empty() && !redraw && task.redrawn) {
            if let Some(stage) = stage_of(&text) {
                task.stage = stage;
            }
            task.push_log(text);
        }
        task.redrawn = redraw;
        publish(state, &mut queue, false);
    };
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
                    // The bar clears what a longer line before left with
                    // an escape, which is nothing in a log.
                    take(text.replace("\x1b[K", ""), byte == b'\r');
                }
                byte => line.push(byte),
            }
        }
    }
    if !line.is_empty() {
        take(String::from_utf8_lossy(&line).into_owned(), false);
    }
}

/// Cancels reading `id`: takes it out of the queue, or stops it going.
fn cancel(state: &State, id: u64) {
    let mut queue = state.queue.lock().unwrap();
    let running = match queue.task(id) {
        Some(task) if !task.phase.over() => {
            let running = task.phase == Phase::Running;
            task.phase = Phase::Cancelled;
            task.stage.name = "cancelled".to_string();
            task.ended = Some(Instant::now());
            task.push_log("cancelled".to_string());
            running
        }
        _ => return,
    };
    if running {
        if let Some(child) = queue.child.as_mut() {
            child.kill().ok();
        }
    } else {
        println!("#{id} cancelled while queued");
    }
    publish(state, &mut queue, true);
}

/// A change to the queue: bumped for the page, and written to the job's
/// folder for the terminal interface — at once where `now`, at most every
/// [`QUEUE_EVERY`] for progress alone.
fn publish(state: &State, queue: &mut MutexGuard<Queue>, now: bool) {
    if now {
        queue.generation += 1;
    }
    let Some(job) = &state.job else {
        return;
    };
    if !now && queue.written.is_some_and(|at| at.elapsed() < QUEUE_EVERY) {
        return;
    }
    queue.written = Some(Instant::now());
    let mut entries: Vec<QueueEntry> = queue
        .tasks
        .iter()
        .map(|task| QueueEntry {
            id: task.id,
            phase: task.phase,
            fraction: task.stage.fraction,
            stage: task.stage.name.clone(),
            elapsed: task.elapsed(),
            name: task.name.clone(),
            run: task.run.clone(),
            density: task.density,
            from: task.from.clone(),
        })
        .collect();
    // Going, then waiting in their order, then the latest over.
    entries.sort_by_key(|e| match e.phase {
        Phase::Running => (0, e.id as i64),
        Phase::Queued => (1, e.id as i64),
        _ => (2, -(e.id as i64)),
    });
    let text: String = entries.iter().map(QueueEntry::to_line).collect();
    let side = job.join(format!("{QUEUE_FILE}.new"));
    if fs::write(&side, text).is_ok() {
        fs::rename(&side, job.join(QUEUE_FILE)).ok();
    }
}

/// A reading, as the queue file holds it: what the terminal interface reads
/// of a server's queue.
#[derive(Clone, Debug, PartialEq)]
pub struct QueueEntry {
    pub id: u64,
    pub phase: Phase,
    /// How far through it is, from 0 to 1.
    pub fraction: f64,
    /// The stage it is at.
    pub stage: String,
    /// Seconds it has run (or ran); seconds it has waited, while it waits.
    pub elapsed: f64,
    /// The map it reads.
    pub name: String,
    pub run: String,
    pub density: f64,
    /// The address it was asked from.
    pub from: String,
}

impl QueueEntry {
    /// The entry as a line of the queue file: its fields a tab apart.
    fn to_line(&self) -> String {
        let clean = |text: &str| text.replace(['\t', '\n', '\r'], " ");
        format!(
            "{}\t{}\t{:.4}\t{}\t{:.1}\t{}\t{}\t{}\t{}\n",
            self.id,
            self.phase.name(),
            self.fraction,
            clean(&self.stage),
            self.elapsed,
            clean(&self.name),
            clean(&self.run),
            self.density,
            clean(&self.from),
        )
    }

    /// What [`QueueEntry::to_line`] wrote.
    fn parse(line: &str) -> Option<QueueEntry> {
        let mut fields = line.split('\t');
        let mut next = || fields.next();
        Some(QueueEntry {
            id: next()?.parse().ok()?,
            phase: Phase::from_name(next()?)?,
            fraction: next()?.parse().ok()?,
            stage: next()?.to_string(),
            elapsed: next()?.parse().ok()?,
            name: next()?.to_string(),
            run: next()?.to_string(),
            density: next()?.parse().ok()?,
            from: next().unwrap_or_default().to_string(),
        })
    }

    /// The queue a server running as the job in `job` last wrote: going,
    /// then waiting in their order, then the latest over.
    pub fn read_all(job: &Path) -> Vec<QueueEntry> {
        fs::read_to_string(job.join(QUEUE_FILE))
            .unwrap_or_default()
            .lines()
            .filter_map(QueueEntry::parse)
            .collect()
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
///
/// Started as a job (by the terminal interface, or `mauro job run`), it
/// reports through the job's folder ([`maur_o::net::monitor`]): running
/// while it serves, and stopped when the folder asks it to stop.
pub fn main(args: Args) -> ExitCode {
    let monitor = Monitor::from_env();
    let result = run(args, monitor.as_ref());
    if let Some(monitor) = &monitor {
        monitor.end(&result.as_ref().map(|_| ()).map_err(|(_, m)| m.clone()));
    }
    match result {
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

    #[test]
    fn the_tiles_bar_is_most_of_a_reading() {
        let line = format!("{PROGRESS_TILES}:  50%|████    | 10/20 [00:04<00:04, 2.50it/s]");
        assert_eq!(bar_of(&line), Some((PROGRESS_TILES, 0.5)));
        assert_eq!(stage_of(&line), Some(Stage::at(PROGRESS_TILES, 0.45)));
        let done = format!("{PROGRESS_TILES}: 100%|████████| 20/20 [00:08<00:00, 2.50it/s]");
        assert_eq!(stage_of(&done).unwrap().name, "making the map");
        assert_eq!(stage_of("  it found 59 lines"), None);
        assert_eq!(bar_of("50% of it|"), None);
    }

    #[test]
    fn a_queue_entry_reads_back_as_written() {
        let entry = QueueEntry {
            id: 7,
            phase: Phase::Running,
            fraction: 0.4512,
            stage: PROGRESS_TILES.to_string(),
            elapsed: 12.5,
            name: "my\tmap.omap".to_string(),
            run: "UNet_1".to_string(),
            density: 12.0,
            from: "10.0.0.2".to_string(),
        };
        let back = QueueEntry::parse(entry.to_line().trim_end()).unwrap();
        assert_eq!(back.name, "my map.omap", "a tab is not a field");
        assert_eq!(
            back,
            QueueEntry {
                name: "my map.omap".to_string(),
                ..entry
            }
        );
        assert_eq!(QueueEntry::parse("7\tlost\t0\tx\t0\ta\tb\t1"), None);
    }
}
