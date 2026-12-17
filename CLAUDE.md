# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

MaUR-O (**Ma**p **U**tils in **R**ust for **O**rienteering) renders OpenOrienteering
Mapper `.omap`/`.xmap` files (and OCAD `.ocd` files, converted to Mapper's format on
the way in) to raster images in pure Rust — no Qt, no Mapper, no graphical
environment. Alongside the renderer it ships benchmarking tools that compare its
output against a ground-truth renderer, and a second, independent pipeline
(`mauro dem`) that extracts elevation/gravity information from a map's
contour lines. `mauro osm` goes the other way: it turns
OpenStreetMap data (plus optional GTFS transit feeds) into a Mapper map, and
`mauro ortho` downloads the aerial orthophoto of a map's ground
(from about fifty open national and regional WMS services across Europe)
and adds it to the map as a template. `mauro net` is the machine-learning side:
it generates a dataset of random maps with pixel labels, trains a U-Net (`burn`)
to read a rendered map back into its opaque area symbols, and turns what it
reads into a map again (`src/net/`, `vectorize.rs`; the backend is a Cargo
feature, `flex` by default, `wgpu` or `cuda` for a GPU). `mauro net photo
train` trains its second network, which reads aerial *photos* into the
classes of a simplified map (`src/net/photo/`: a U-Net on a ResNet
pretrained on ImageNet). All of these are
subcommands of the one binary, `mauro`.

This crate is consumed by the o-mnia web app from a vendored copy (via
`crates/maur-o-wasm`, o-mnia's own wasm-bindgen adapter — see that repo's
`docs/dev/rust-backends.md`). Keep this crate a general-purpose **algorithms
library plus its own CLI tools** — no UI in the library (the `mauro`
binary's terminal interface, `src/bin/mauro/tui/`, is part of the CLI tools,
and only ever builds and runs `mauro` command lines), no o-mnia app policy (Settings,
profiles, project files, extension contracts, worker/store plumbing). A new
capability an app needs is new library/CLI surface here; the app-facing
wiring (wasm export, job protocol, UI) belongs in o-mnia, not here.

## Commands

```bash
cargo build --release                          # build everything; the binary is target/release/mauro
cargo test --all-targets --locked              # run all tests (unit + integration)
cargo test --doc --locked                      # doc tests (the render_map example in lib.rs)
cargo test <test_name>                         # run a single test by name (substring match)
cargo test --test cli                          # run just one integration test file (tests/cli.rs)
cargo fmt --all --check                        # formatting check (CI-enforced)
cargo clippy --all-targets --locked -- -D warnings   # lints (CI-enforced, warnings are errors)
cargo doc --no-deps --locked                   # doc build; every public item must have a doc comment
                                                # (RUSTDOCFLAGS=-D warnings in CI, #![warn(missing_docs)] in lib.rs)
```

CI (`.github/workflows/ci.yml`) runs the above across Linux/macOS/Windows plus an
MSRV check pinned to Rust 1.95 (the floor set by `burn`). There is no
Cargo workspace — one crate, one binary (`mauro`) with a subcommand per tool.

### The `mauro` subcommands

| Subcommand | Purpose |
| --- | --- |
| `mauro render` | Render a single map to PNG/BMP/TIFF/JPEG, or to SVG. |
| `mauro benchmark create` | Build a benchmark archive (maps + ground-truth reference images) from a folder of maps or a single map (in which case one test map per symbol is generated). |
| `mauro benchmark run` | Run a benchmark archive: render every map, diff against the reference, write a report under `Results/`. |
| `mauro dem` | Run the 5-step elevation-extraction pipeline (see below) on one map, writing an elevation GeoTIFF. |
| `mauro dem-eval` | Score a predicted DEM GeoTIFF against a ground-truth one (MSE/RMSE/MAE + error maps). |
| `mauro osm` | Convert OpenStreetMap XML (a file, or downloaded for an area from the Overpass API with `--download`) into an `.omap` drawn to ISSprOM 2019 (default) or ISOM 2017-2, or (`--standard osm`, optionally with GTFS feeds) styled like openstreetmap-carto. |
| `mauro ortho` | Download a map's aerial orthophoto from the best open WMS for its place (European national/regional agencies) and add it to the map as a georeferenced template. |
| `mauro net dataset` | Generate a dataset of random maps out of one map's symbol set: maps, images and per-pixel labels (`images/`, `gt/`, `classes.json`). `--min-resolution/--max-resolution` draws each map at its own density (same pixels, more or less ground; `resolutions.csv`), which gives the U-Net a scale head. |
| `mauro net grid-to-map` | Turn a label grid back into a map (the way back from `gt/`). |
| `mauro net train` | Train a network on such a dataset: a U-Net (`--model unet`, the default) or a tree of curves (`--model tree`, `src/net/tree.rs`, `tree_training.rs`). `--dashboard` for burn's live terminal dashboard (U-Net only); the TUI's job screen replaces it. |
| `mauro net image-to-map` | Read a picture of a map back into a map with a trained run, and score it by drawing it again. The picture's density comes from `--resolution`, `--dpi`, the scale head or `classes.json`, and a picture outside the densities the run was trained over is resampled to the nearer end of them before it is read. |
| `mauro net show-batches` | Draw the batches a run would be trained on, from the tensors, to check the labels. |
| `mauro net photo train` | Train the photo network (`src/net/photo/`) on a dataset of aerial photos and their classes (CluMaIn's frame folders: the photos `metadata.json` lists in `photos[]` or a `foto.jpg`, `classi[-<id>].png`, optionally `osm-classi.png`, `metadata.json`, and `classes.json`), split into training and validation **by place**; `--backbone-weights` is a ResNet-18/34 `.safetensors` of ImageNet weights, `--warm-start` another run. Reads OpenStreetMap's classes too where the frames have them (`--no-osm` not to), validated in three modes (both, photo alone, OSM alone); plan in `mds/PhotoOsm.md`. |
| `mauro net photo image-to-map` | Read an aerial photo with a trained photo run into a simplified `.omap` (`net/photo/predict.rs`): one plain area symbol per class, the photo tiled, resampled to the density the run trained at (`--pixel-size`, a world file, or the run's `ground_resolution`). |
| `mauro net overprint show` | Draw courses onto clean maps of OrMaI's overprint dataset (`net/overprint/`: `data.rs` reads the unpacked zip, `synthetic.rs` picks the map's own or a library course) in a random look (`src/overprint.rs`, on `course::layout`), writing each map, its mask and `samples.json`. The first piece of the overprint network planned in `mds/Overprint.md`. |
| `mauro net terrain show` | Draw samples of OrMaI's terrain mask dataset (`net/terrain/`: `data.rs` reads the unpacked `mask-v<N>.zip`, `augment.rs` changes a map and its mask together by a random `Recipe`: a new sheet, boxes over the terrain, a course, a description table, turns, a tilt, a crop, a print), writing each sample, its mask, an overlay and `samples.json`. The first piece of the terrain network planned in `mds/Terrain.md`. |
| `mauro net terrain train` | Train `terrain/is_terrain` (`net/terrain/net.rs`: a U-Net of five halvings, one logit a pixel) on samples `augment.rs` makes anew every epoch (`batches.rs`: one square canvas, padding left out of the loss), BCE + Dice (`training.rs`), then score the best epoch (`evaluate.rs`: IoU, border within 1 mm, `errors/`). `--train-split test --valid-split test` trains a first network on the fixed test set, divided by group, to propose masks with: never an evaluation. A TUI job; `sbatches/terrain_train.sbatch`. |
| `mauro net terrain image-to-mask` | Read pictures (files, a dataset folder's `--split`, a folder) with a terrain run and write each answer as OrMaI's mask shapes (`net/terrain/shapes.rs`: outlines traced, simplified, nested into add/cut ops; `predict.rs`), plus the mask and an overlay, to be proposed on `/label/mask`. |
| `mauro net overprint train` | Train `overprint/has_course` (`net/overprint/net.rs`: a residual net whose 1/16 heat map is pooled into the map's chance by a soft maximum) on that dataset's real maps plus each clean one with a course drawn on (`batches.rs`: whole maps, landscape, on 512-px canvases with a fixed number of slots, so CUDA sees few shapes; never above `MAX_BATCH_PIXELS`), then score it (`evaluate.rs`: threshold for `--recall` on val, test scored at it, `evaluation.json`, `scores.csv`, `mistakes/`). A TUI job; `sbatches/overprint_train.sbatch`. |
| `mauro net web` | Serve a test page (`tiny_http`, native-only; the page is `net_web.html`, compiled in): import a map, draw it on the left, read it with a run (`image-to-map` as a child process) and draw the result on the right, the two SVG views panned/zoomed together. One shared session, no auth, `--bind 0.0.0.0` by default (VPN). From the TUI it is a background job of kind `Server` (`jobs::SERVER`, its own jobs tab), reporting through `net/monitor.rs` like a training; `s` on its watch screen stops it (`Server::unblock`). Readings are a FIFO queue on one worker thread; the server writes it to the job folder's `queue` file (`net_web::QueueEntry`), which `tui/watch.rs` draws as a bar plus a list and the jobs list sums up. Progress is parsed from `image-to-map`'s tiles bar (`ReadBackSettings::progress`, `PROGRESS_TILES`). |
| `mauro net describe` | Write each network's architecture (`net/describe.rs`) into the versioned `networks/` folder; `--check` is the CI/hook gate. |
| `mauro job run` | Run a training in the foreground as a job the TUI can watch: makes the job folder (`jobs::create`, with `host=`/`slurm=`), runs the command with `MAURO_JOB_DIR` set, tees its output into `output.log`. What `sbatches/*.sbatch` use, so the TUI on the login node watches a GPU node's run through the shared home. |

`src/bin/mauro/main.rs` is only the dispatcher (the clap `Cli`, one module per
subcommand, each module's `Args` and `pub fn main(args) -> ExitCode`). A usage
error is exit code 1 for every subcommand. A bare `mauro` in a terminal opens
the ratatui interface in `src/bin/mauro/tui/` (elsewhere it prints help, exit
1). Its rule: a screen never runs a tool itself — it builds the subcommand's
argument list, checks it with `tui::check` (the same clap `Cli`), and runs
`mauro` with it as a child process (`tui/job.rs`, which sets
`progress::LIVE_ENV` so progress bars still draw through the pipe) — so it
can't drift from the CLI. The one exception to "runs and waits" is a long job
(`mauro net train`, or the `mauro net web` server: a `Tool::background()` kind): `jobs.rs` (outside
`tui/`, shared with `mauro job run`) starts it
detached (own process group, output to a file) with `MAURO_JOB_DIR` set, and
it reports through that folder (`net/monitor.rs`: `status`, `losses`, and a
`control` file for pause/stop). The home screen's jobs panel lists those
folders and `tui/watch.rs` draws one, so closing the TUI never touches the job.
A status carries the run's `host`: the watcher only looks a job's pid up in
`nvidia-smi` on that same machine. Each screen (`tui/screens/<subcommand>.rs`) is a
`form::Tool` on the shared `form::Form`; a field naming its clap argument
(`Field::arg("id")`) takes its help and default from clap, so don't copy those
into the TUI. Defaults are not in the clap definitions: every option's default is in
`config/defaults.toml` (a table per subcommand, a key per arg id), applied to
the parser at run time by `src/bin/mauro/defaults.rs` — always build the
parser with `crate::defaults::command()`, never `Cli::command()`/`Cli::parse`,
or the defaults are missing and the args they make optional are required.
A new option with a default gets a key there and in `tests/data/defaults.toml`,
the fixed copy the binary's unit tests run on so that a default changed with
the TUI's Ctrl+D cannot break them (`every_default_is_an_argument_and_parses`
checks both files' keys). Adding or renaming a flag: update that subcommand's screen too —
a stale arg id panics `Form::new`, caught by `every_tool_opens_and_draws_its_screen`,
and a flag a screen still emits fails that screen's unit tests. Each
subcommand module also has `exit_meaning(code)`, mirroring its doc comment's
exit codes, which the job screen shows; keep the two in sync. Full CLI
flags for each are documented in its module's own top-of-file doc comment
(`src/bin/mauro/*.rs`) and in `README.md`'s Usage section. When changing a
flag, default or exit code, update both (and `--help` text in the clap
definition) — they are kept in sync by hand.

Quick smoke test: `cargo build --release && ./target/release/mauro render maps/forest_sample.omap`

Rendering text correctly wants the system's `fontconfig` library (see
[README's Fonts and fontconfig section](README.md#fonts-and-fontconfig)) — it's
loaded by name at runtime (`dlopen`), never linked, so it's not needed to build.

## Architecture

Everything is built on one data model: [`map.rs`](src/map.rs) is what a map file
says. [`xml_reader.rs`](src/xml_reader.rs) parses a file into it,
[`xml_writer.rs`](src/xml_writer.rs) writes one back out, and every other module is
a *consumer* of that model — a new thing to do with a map is a new module, not a new
parser. [`ocd.rs`](src/ocd.rs) reads OCAD's binary `.ocd` format by converting it to
the same `map.rs` model (`ocd_crs.rs` maps its coordinate-system number to an
EPSG code). Start reading at **`src/lib.rs`**'s own crate-level doc
comment — it is a short, current map of how every module fits together and is
worth reading in full before making cross-cutting changes.

There are two largely independent pipelines living in this one crate:

### 1. Rendering pipeline (`mauro render`, `mauro benchmark run`)

`render::render_map` is the whole thing in one call: read the file, build
renderables, rasterize.

- **`renderer.rs`** turns map objects into an internal `Path` IR (draw order,
  dash groups, mid symbols, area fill patterns) — kept backend-independent so
  `geometry.rs` doesn't depend on `tiny-skia`; conversion to `tiny_skia::Path`
  happens only at paint time.
- **`geometry.rs`** / **`qbezier.rs`** are the exact-arithmetic layer: path
  flattening, offsetting, tangents. `qbezier.rs` is Qt's own bezier-offset
  algorithm, ported to keep border rendering pixel-faithful to Mapper.
- **`text.rs`** is font loading/shaping/layout (`fontdb` + `rustybuzz` +
  `ttf-parser`, the same stack `resvg` uses), laid out large and scaled down.
- **`render.rs`** is the map-file-to-pixel-buffer glue shared by `mauro render`
  and `mauro benchmark run`, so both draw a map through identical code.

**Benchmarking** (`mauro benchmark create` → `mauro benchmark run`) exists because "close enough"
can't be judged in the abstract: a suite is scored against an external ground-truth
OMap renderer (see `mauro benchmark create`'s `<renderer>` arg). Key pieces:
`all_symbols.rs` (one generated test map per symbol, laid out by running the
renderer over each object to measure it), `naming.rs` (the ordinal naming rules a
benchmark archive must follow, and how to repair one that doesn't), `differences.rs`
(the pixel diff + the antialiasing-vs-real classification — see
[ImplementationDetails.md § Antialiasing](mds/ImplementationDetails.md#antialiasing)
for *why* that split exists and how it's computed). Full details, including the
exact on-disk archive/results layout, are in **`mds/ImplementationDetails.md`**.

### 2. Contour-to-elevation pipeline (`mauro dem`)

A five-step algorithm, specified in full (including all math/force-model
parameters) in **`mds/Contours-to-Raster.md`** — read that doc before touching
this pipeline; the source is a fairly literal implementation of it and the doc
names the concepts the code assumes you already know (Flying Ends, Rain Drop
Productions, the Contour Raster's reserved pixel values, etc). One source file per
step, named to match:

- `contour_symbols.rs` — classifies a map's symbols into the 4 families the
  algorithm cares about (Contours, Slope Lines, Jumps, Heavy Objects).
- `contour_geometry.rs` — Appendices 1 & 2 of the doc (bezier→LineString, LineString→buffered polygon).
- `gravity_model.rs` — Step 1's data model (per-contour downhill-direction evidence).
- `contour_raster.rs` — the Contour Raster itself (Step 1) + the Appendix 4 pixel-walk used by Steps 1 and 3.
- `step1_extract.rs` → `step2_obvious_gravity.rs` → `step3_rain_drop.rs` (also the shared Rain Drop Production engine) → `step4_elevation.rs` → `step5_elevation_raster.rs` / `step5_gravity_raster.rs` — the steps in order.
- `contours_to_raster_config.rs` — the ~35 tunable parameters, read from `config/contours_to_raster.conf` (a hand-rolled `key = value` format; no serde/toml dependency in this crate for one 35-line file).
- `dem_from_contours.rs` — Steps 1–5 in memory on an already-parsed `Map`, with a progress callback and no file I/O: the library entry point (used by the wasm build) parallel to `mauro dem`.
- `contours_to_raster_svg.rs` — the `--create_svg` diagnostic dumps (one SVG per sub-stage, see the doc's "Visualization" section).
- `geotiff.rs` — georeferencing (affine transform + GeoTIFF tags) for the final elevation raster.

`dem.rs` (terrain shading for display) and `dem_geo_tiff_evaluator.rs` (scoring a
predicted DEM against ground truth, used by `mauro dem-eval`)
are related but downstream of this pipeline's output, not part of it.

### Other consumers of `map.rs`

- **`course.rs`** — lays a course (start triangle, control circles, connecting lines, numbers) over a map.
- **`overprint.rs`** — draws a course onto a map *image* in a random look, with a mask of what it drew (the overprint network's synthetic positives; the course cleaner planned in `mds/Overprint.md` will use it too).
- **`route.rs`** + **`runnability.rs`** — `runnability` turns a map into a per-cell running-speed grid; `route` searches it for the fastest path between two points.
- **`snap.rs`** — what a control point can be placed on (proximity to point features).
- **`stats.rs`** — counts of a map's objects/symbols/lengths/areas.
- **`svg.rs`** — writes the renderer's own renderables out as SVG vector paths instead of rasterizing them.
- **`validate.rs`** — checks a map against a mapping standard (ISOM/ISSprOM).
- **`tree_vector.rs`** — a tree-network answer (cuts + a symbol per leaf) as polygons, by clipping with the cuts (`geo` boolean ops); `vectorize::objects_of_regions` writes them as map objects. The network's side-of-a-cut definition (`net::tree::signed_distance`) must stay the polygon parity this uses, or the export stops matching what was trained.

### OpenStreetMap → map (`mauro osm`)

The one pipeline that *produces* a map rather than consuming one: `osm.rs`
parses `.osm` XML; the symbols come from an `OsmRules` (in `osm_convert.rs`):
`osm_orienteering.rs` (`--standard issprom|isom`, the default) is a standard's
symbol set, copied verbatim from `maps/ISSprOM_4k.omap` / `maps/ISOM_10k.omap`,
plus tag→code rules; `osm_style.rs` (`--standard osm`) is the
openstreetmap-carto symbol set and tag→symbol rules. `osm_convert.rs`
projects to UTM, clips, cuts land cover largest-first where the standard's
colour order would hide it, and writes the map through `xml_writer.rs`.
Optional overlays, `--standard osm` only: `bus.rs` (bus/train lines from
OSM route relations or GTFS), `bundle.rs` (lines sharing a street laid out
side by side), `map_areas.rs` (event map areas from a CSV).
`osm_download.rs` says what to ask the Overpass API for an area (the query,
reading its error remarks) and never touches the network; the binary does
the HTTP (`ureq`, native-only, as in `mauro ortho`), and its integration
tests cover only the offline paths.

### Orthophotos (`mauro ortho`)

`orthophoto.rs` says *what* to download and never touches the network: a
map's place on the earth (`ref_point_deg`), the CRS to ask in (the map's
own, else EPSG:3857, else 4326 -- the footprint in those is laid out from
the reference point on the ellipsoid, and Mapper reprojects the image), the
tile grid, `GetMap` URLs (WMS 1.1.1, or 1.3.0 where a server speaks nothing
else), capabilities parsing, the world file, and what counts as "no photo"
in a coverage probe. `orthophoto_services.rs` is the hand-checked list of
services, in priority order (city before region before country). The binary
asks each service whose box holds the map for a small transparent probe and
takes the first with photos of all of it. `image_template.rs` adds the image
to the map file as a `TemplateImage` by editing the file's *text*, not by
round-tripping through `map.rs`, which would lose everything Mapper keeps
that the model doesn't. The binary does the HTTP itself (`ureq`, a
native-only dependency, so o-mnia's wasm build never sees it). Its
integration tests (`tests/add_orthophoto.rs`) cover only the offline exit
paths, so CI never depends on anyone's server.

### Photos → simplified map (`mauro net photo train`)

`src/net/photo/` is a second, self-contained network sharing only the
task-neutral parts of `src/net/` (`blocks.rs` — `DoubleConv`, `UpBlock`,
which `unet.rs` re-exports — `describe.rs`, `registry.rs`, `monitor.rs`, and
the run-folder helpers of `training.rs`). `data.rs` reads the frame folders,
splits by place (`split_by_place`: squares of ground, frames crossing a
border dropped), weights classes by median frequency and augments the photos
(colour, blur, mirror; never rotation, the frames come rotated), and
draws one of a frame's photos per epoch (validation a fixed one);
`osm_augment.rs` switches the photo or OpenStreetMap off now and then and
spoils OpenStreetMap, so the network does not just copy it; `resnet.rs` is torchvision's ResNet-18/34 with torchvision's module names, so
`load_pretrained` reads published `.safetensors` weights by name (only
`downsample.0/1` is remapped); `unet.rs` is the decoder on it plus a full
resolution branch, and `osm.rs` the OpenStreetMap branch whose features
(1×1 projections started at zero, so a warm start changes nothing) are
added to the photo's at every size, a switched-off input skipped per
sample; `training.rs` is the weighted cross-entropy, per-class and
mean IoU metrics, and the run, with the encoder in its own learning-rate group
(`ModuleLrScheduler::with_group`). Label value 255 is ignored, 0 is the
background.

### Benchmark support modules

`archive_info.rs` (reads an archive's `info.txt` back), `progress.rs`
(tqdm-style progress bar), `report.rs` (word wrapping for the `.txt` reports).

### Network descriptors (`networks/`)

A network's architecture is *declared* beside its `forward` (`UNetConfig::describe`,
`TreeNetConfig::describe`, built with `net/describe.rs`'s `Node`/`edge` builder)
and registered as a versioned JSON in `networks/<scope>/<net>/<version>.json`
(`image_to_omap/unet`, `image_to_omap/tree`, `photo_to_map/resnet_unet` —
`PhotoUNetConfig::describe`, which nests `resnet::describe` —, `overprint/has_course` —
`HasCourseConfig::describe`)
by `mauro net describe` (`net/registry.rs`); the o-mnia-independent MauNeVi
visualizer reads that folder and nothing else. **Changing a network's layers,
widths or tensor shapes means updating its `describe` and running
`mauro net describe`, committing `networks/` with the change** — CI, the
`tests/net_describe.rs` test and the optional `.githooks/pre-commit` all run
`--check`. A `forward_tapped` reports every tensor's shape under the name its
edge has, and each network's `the_descriptor_matches_the_forward_pass` test
holds the declaration to it; a new layer in a `forward` needs a tap and an edge.
The hash that decides "new version" covers the architecture only (not the date
or commit), and registered files are never rewritten.

## Testing conventions

- Integration tests (`tests/*.rs`) drive the **built `mauro` binary** via `assert_cmd`,
  not the library directly, where the CLI's exit codes and messages are the
  documented contract being tested (see `tests/cli.rs`'s own doc comment).
- Unit tests for pure-arithmetic modules (`geometry.rs`, `qbezier.rs`) check
  specific geometric invariants (extents, offset direction, slice round-trips),
  not just "it compiles."
- Shared fixtures live in `tests/data/` (`*.xmap` maps, `bologna_sample.osm`, a `gtfs_sample/` feed).
- `tests/regressions.rs` pins inputs that once broke something, each as a minimal hand-written map.
- `maps/` holds sample maps used in the README and manual smoke-testing.
  `benchmarks/`, `Results/`, `dataset/`, `no_public_maps/`, `trainings/` are all
  gitignored — local/generated data, not tracked in the repo.

## Other docs worth knowing about

- **`mds/ImplementationDetails.md`** — crate/dependency stack, full source-layout
  table, benchmark archive format, antialiasing classification.
- **`mds/Contours-to-Raster.md`** — the full spec for the `mauro dem`
  pipeline (algorithm steps, appendices, every config parameter's meaning).
  **`mds/Contours-to-Raster-Overview.md`** is a short, implementation-free,
  mathematically-formal account of the same algorithm.
- **`mds/bug.md`** — known rendering discrepancies against the ground-truth
  renderer, with pictures.
