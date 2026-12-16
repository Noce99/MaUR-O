# MaUR-O

[![Crates.io](https://img.shields.io/crates/v/maur-o.svg)][crate]
[![CI](https://github.com/Noce99/MaUR-O/actions/workflows/ci.yml/badge.svg)](https://github.com/Noce99/MaUR-O/actions/workflows/ci.yml)

This is a **Ma**p **U**tils project written in **R**ust for **O**rienteering.

![Side by side comparison of a map rendered by MaUR-O against the ground-truth renderer](mds/assets/side_by_side_valserena.png)
*The ground-truth renderer's output (left) side by side with MaUR-O's own rendering of the same map (right). Map: Valserena, owned by [Polisportiva Masi](https://www.polmasi.it/attivita_sportive/palestra/orienteering.it.html) and made by [Samuele Curzio](https://mapsamthing.com/en/) and [Remo Madella](https://www.remmaps.it/).*

It renders [OpenOrienteering Mapper](https://www.openorienteering.org/apps/mapper/)
`.omap`/`.xmap` files to raster images (PNG, BMP, TIFF, JPEG) from the command
line, without needing Mapper itself, Qt, or a graphical environment installed.
OCAD `.ocd` files — versions 6 through 12 and 2018 — are read too, converted
to Mapper's format on the way in, so the same tools work on either.
Alongside the renderer, it ships a small pair of benchmarking tools that build
and run suites of maps to measure how closely the renderer's output matches a
ground-truth reference — useful both for tracking rendering fidelity over time
and for spotting real regressions among the noise two rasterizers naturally
disagree on.

It also ships tools that go beyond drawing a map:

- **`mauro dem`** reconstructs an elevation model (a GeoTIFF) from a
  map's contour lines, and **`mauro dem-eval`** scores such a model
  against a ground-truth one;
- **`mauro osm`** turns OpenStreetMap data — from a file, or downloaded for
  an area — into a Mapper map: a base for an orienteering map drawn to
  ISSprOM 2019-2 or ISOM 2017-2, or a map styled like openstreetmap.org,
  optionally with bus and train lines from GTFS feeds;
- **`mauro ortho`** downloads the aerial orthophoto of a map's ground from
  a national or regional mapping agency (about fifty open services across
  Europe) and adds it to the map as a georeferenced template;
- **`mauro terrain`** downloads the terrain model (DTM) of a map's ground —
  Emilia-Romagna's 0.5 m LiDAR surveys, or 10 m for all of Italy — as an
  elevation GeoTIFF in the map's own CRS, the ground truth `mauro dem-eval`
  scores `mauro dem` against;
- **`mauro contours`** draws that terrain model's contour lines into the map,
  at a given equidistance, in blue copies of the map's own contour, index
  contour and form line symbols;
- **`mauro tiles build`**, **`mauro tiles query`** and **`mauro tiles serve`** keep maps in, read
  them back from, and show on a web page, a MOT archive: a tiled, compact vector format meant to hold every map
  of the world as one map (a draft, see `mds/MOT-Format.md`).

Everything is also usable as a Rust library (`maur_o`): besides rendering, it
covers OCAD import, course layout, runnability grids and route finding,
map validation against ISOM/ISSprOM, statistics and SVG export. The crate-level
documentation (`cargo doc --open`) is the map of how those modules fit
together.

## Table of Contents

- [Installation](#installation)
  - [Fonts and fontconfig](#fonts-and-fontconfig)
- [Usage](#usage)
  - [The terminal interface](#the-terminal-interface)
  - [`mauro render`](#mauro-render)
  - [`mauro benchmark create`](#mauro-benchmark-create)
  - [`mauro benchmark run`](#mauro-benchmark-run)
  - [`mauro dem`](#mauro-dem)
  - [`mauro dem-eval`](#mauro-dem-eval)
  - [`mauro osm`](#mauro-osm)
  - [`mauro ortho`](#mauro-ortho)
  - [`mauro terrain`](#mauro-terrain)
  - [`mauro contours`](#mauro-contours)
  - [`mauro tiles build`](#mauro-tiles-build)
  - [`mauro tiles query`](#mauro-tiles-query)
  - [`mauro tiles serve`](#mauro-tiles-serve)
- [Using it as a library](#using-it-as-a-library)
- [Development](#development)
- [Implementation Details](#implementation-details)
- [Known Limitations](#known-limitations)

## Installation

Dependencies:

- **A working `cargo`/Rust toolchain, version 1.88 or newer** (edition 2021).
  1.88 is the floor set by the `image` crate; everything else in the
  dependency tree asks for less.

That is all it takes to build: no C toolchain, no `pkg-config`, no `-dev`
package. Drawing *text* correctly wants one ordinary runtime library on top —
see [Fonts and fontconfig](#fonts-and-fontconfig).

CI builds and tests the crate on Linux, macOS and Windows, but rendering
fidelity has only been benchmarked on Linux so far — on macOS and Windows text
falls back to a different font resolver (see
[Fonts and fontconfig](#fonts-and-fontconfig)).

Build everything with:

```bash
cargo build --release
```

Everything is one executable, `target/release/mauro`, with a subcommand per
tool:

| Subcommand | What it does |
| --- | --- |
| [`mauro render`](#mauro-render) | Renders one map to a PNG/BMP/TIFF/JPEG image, or to SVG. |
| [`mauro benchmark create`](#mauro-benchmark-create) | Builds a benchmark archive: maps plus reference images from a ground-truth renderer. |
| [`mauro benchmark run`](#mauro-benchmark-run) | Runs a benchmark archive and reports where MaUR-O's renderings differ. |
| [`mauro dem`](#mauro-dem) | Reconstructs an elevation GeoTIFF from a map's contour lines. |
| [`mauro dem-eval`](#mauro-dem-eval) | Scores a predicted elevation GeoTIFF against a ground-truth one. |
| [`mauro osm`](#mauro-osm) | Converts OpenStreetMap data into a Mapper map, drawn to ISSprOM, ISOM or openstreetmap.org's look. |
| [`mauro ortho`](#mauro-ortho) | Adds the aerial orthophoto of a map's ground to it as a template. |
| [`mauro terrain`](#mauro-terrain) | Downloads the terrain model (DTM) of a map's ground as an elevation GeoTIFF. |
| [`mauro contours`](#mauro-contours) | Draws a terrain model's contour lines into a map, at a given equidistance. |
| [`mauro tiles build`](#mauro-tiles-build) | Converts maps into a MOT archive (tiled world map, in PMTiles). |
| [`mauro tiles query`](#mauro-tiles-query) | Lists the objects of a MOT archive around a place, by symbol. |
| [`mauro tiles serve`](#mauro-tiles-serve) | Serves a MOT archive as a slippy map to look at in a browser, drawn with the crate's renderer. |

`mauro --help` lists them, and every one of them takes `--help` and
`--version` (`mauro render --help`). `mauro` on its own, in a terminal,
opens [an interactive interface](#the-terminal-interface) to the same
tools.

To put `mauro` on your `PATH` instead, run `cargo install --path .` from a
checkout.

### Fonts and fontconfig

To render text correctly, MaUR-O wants a
[fontconfig](https://www.freedesktop.org/wiki/Software/fontconfig/) runtime
library — already present on essentially every desktop Linux install:

- Debian/Ubuntu: `apt install libfontconfig1`
- Fedora: `dnf install fontconfig`
- Arch Linux: `pacman -S fontconfig`

It is opened by name when the first map with text is drawn, never linked, so
it is a requirement for *correct output* rather than for building. If it is
missing, MaUR-O prints a warning once and carries on.

**That fallback matters more than it sounds.** fontconfig is what resolves a
family name the same way Qt and Mapper do. Without it the job falls to
`fontdb` alone, which picks a different font for a generic family like "Sans
Serif" — and the substituted font has different glyph widths and line
heights. So the text is not merely set in another typeface, it is drawn *in
different positions*: labels shift, and successive lines of a block drift
further apart as the line-height error accumulates. Nothing about the image
looks broken, because the geometry is untouched and only the text is wrong.

Concretely, rendering `maps/city_sample.omap` with and without fontconfig
moves **0.66% of all pixels**, at a mean error of 499 out of 765 — the scale
of black glyphs landing on white paper, not of soft edges. A benchmark run
counts every one of those as a *real* difference rather than as antialiasing
(see [Antialiasing](mds/ImplementationDetails.md#antialiasing)), so a suite
run on a machine without fontconfig reports spurious failures on every map
carrying text.

On MacOS, on Windows, and on any other platform without fontconfig, this
fallback is what runs.

## Usage

### The terminal interface

Run `mauro` with no arguments, in a terminal, and it opens a full-screen
interface instead of printing its help: the tools in a list, and for each a
form to fill in.

```bash
./target/release/mauro
```

Every tool has a screen: its options as a form, files and folders picked
from the disk (type the start of a name to jump to it), and the help of the
option being filled in beside it — the same text `--help` prints. Beside
the form, what can be known before running:

- `render` reads the map — scale, objects, symbols, where it is placed — and
  says how large the image will be, in pixels and on the ground, as the
  options change;
- `osm` measures the area asked for, against the download limit, and the
  scale the map comes out at;
- `ortho` and `terrain` find where the map is on the earth, and which
  services cover it, to choose among;
- `dem` reads the map; `benchmark run` reads the archive: how many maps and
  references it holds, and what they were drawn at.

Every screen builds an ordinary `mauro` command line, shown at the bottom as
it is filled in, and running it runs exactly that, its output (progress bars
included) shown as it comes: what the interface does can always be done
again from the shell.

`↑`/`↓` move between fields, `←`/`→` change a choice, `Enter` picks or runs,
`Ctrl+R` runs from anywhere on the form, `Esc` goes back, and `q` (on the
list) or `Ctrl+C` (anywhere) quits. Given no arguments where there is no
terminal — in a script, or with its input or output redirected — `mauro`
prints its help and exits with 1, as before.

### `mauro render`

Renders a single map to a raster image, or to an SVG drawing.

```
mauro render [-r px-per-meter] [-f meters | -w left,top,right,bottom] <map-file> [image-file]
```

| Argument | Meaning |
| --- | --- |
| `<map-file>` | The map to render: `.omap`/`.xmap`, or an OCAD `.ocd` file. Which it is is decided by what is in the file, not by its name. |
| `[image-file]` | Where to write the image. The file suffix (`.png`, `.bmp`, `.tif`, `.jpg`, or `.svg` for vector output) selects the format; defaults to the map file's name with a `.png` suffix. |
| `-r, --resolution <N>` | Pixels per meter on the ground (default `3`). |
| `-f, --frame <N>` | Width of the white frame added on every side, in meters on the ground (default `50`). |
| `-w, --window <L,T,R,B>` | Render only this rectangle of the map, in map coordinates (mm on the paper, `y` down, as Mapper stores them), instead of the whole map. Cannot be combined with `--frame`. The image's top-left corner is the window's, so a map point's pixel is known exactly. |

This is the tool to reach for to just look at a map:

```bash
cargo build --release
./target/release/mauro render maps/forest_sample.omap
```

![A forest orienteering map rendered by mauro render](mds/assets/forest_sample.png)
*`maps/forest_sample.omap` rendered by `mauro render`.*

To look closely at one part of a map, or to draw something over the image
at known positions, render a window instead. Here a square of 20 by 20 mm on
the paper (200 by 200 m at 1:10000), whose top-left pixel is map point
`(85, 40)`:

```bash
./target/release/mauro render -r 10 -w 85,40,105,60 maps/forest_sample.omap closeup.png
```

A map point `(x, y)` lands at pixel `((x - left), (y - top))` times
`resolution × scale / 1000` pixels per mm — in the example above,
`10 × 10000 / 1000 = 100` pixels per mm, so the image is 2000 × 2000 pixels.

Writing to a `.svg` file instead draws the map as vector paths, sharp at any
size. `-r` has no meaning there (there are no pixels), the frame is left empty
rather than white, and `--window` is not supported — an SVG is always the
whole map:

```bash
./target/release/mauro render maps/forest_sample.omap forest_sample.svg
```

It prints the image size, the ground size, and the map scale it read. Exit
codes: `0` success, `1` a usage error, `2` the map cannot be read, `3` its
geometry cannot be built, `4` the image cannot be saved.

### `mauro benchmark create`

Builds a benchmark archive: it takes a set of maps and a *ground-truth
renderer*, has that renderer draw each map, and packages both together
following the naming rules `mauro benchmark run` expects.

```
mauro benchmark create [OPTIONS] <renderer> <source>
```

| Option | Meaning |
| --- | --- |
| `<renderer>` | Path to the ground-truth renderer executable — [see below](#ground-truth-renderer). |
| `--renderer-arg <ARG>` | An argument put before the renderer's own, repeatable: `--renderer-arg render` makes `mauro` itself the renderer. |
| `<source>` | Either a folder, searched recursively for `.omap`/`.xmap` files, or a single map file, which is instead split into one generated map per symbol on a grid of test objects. |
| `-o, --output <FILE>` | Archive path to write. Defaults to `benchmarks/benchmark_<source name>_<resolution>_px_m.zip`; the containing folder is created if needed. |
| `--force` | Overwrite the output archive if it already exists. |
| `-r, --resolution <N>` | Resolution of the reference images, in pixels per meter on the ground (default `3`). |
| `-f, --frame <N>` | Width of the white frame added on every side, in meters on the ground (default `50`). |
| `--filter <TEXT>` | Only include maps whose name contains this text. |

```bash
cargo build --release
./target/release/mauro benchmark create /path/to/ground_truth_renderer maps/ISOM_10k.omap
```

This writes `benchmarks/benchmark_ISOM_10k_3_px_m.zip`. Exit codes: `0`
success, `1` a usage or setup problem, `2` a map failed to render.

![Generated per-symbol test grids from a mauro benchmark create run: area fill patterns, line dash groups, rotated text samples, and point symbol rotations](mds/assets/symbols_benchmark.png)
*A handful of the maps `mauro benchmark create` generates when `<source>` is a single map file: one per symbol, each a grid of test objects at every size and rotation that symbol needs checked.*

#### Ground-truth renderer

**This tool needs an external, ground-truth OMap renderer** — it does not
render the reference images itself, since the whole point is to compare this
project's own renderer against an independent one. Any command-line tool
that reads a map file and two options (resolution, frame) and writes an
image works; the
[`mapper_cmd_rederer`](https://github.com/Noce99/mapper_cmd_rederer) fork of
OpenOrienteering Mapper's own command line renderer, built from source, is
the one this project was benchmarked against. It is asked for its version
once (`<renderer> --version`, recorded in the archive's `info.txt`), then
invoked once per map as

```
<renderer> <map-file> <image-file> -r <px-per-meter> -f <meters>
```

which is also how `mauro render` is called, so MaUR-O itself can be the
renderer, the `render` subcommand given with `--renderer-arg`:

```bash
./target/release/mauro benchmark create --renderer-arg render ./target/release/mauro maps/ISOM_10k.omap
```

It is a handy way to try the tooling out, though a suite built that way only
measures MaUR-O against itself.

### `mauro benchmark run`

Runs a whole benchmark suite — a zip archive of maps plus reference images —
in one pass: renders every map, compares it against its reference, and
writes a difference report.

```
mauro benchmark run [OPTIONS] <archive.zip>
```

| Option | Meaning |
| --- | --- |
| `<archive.zip>` | The benchmark archive, as produced by `mauro benchmark create`. |
| `--results <DIR>` | Where the run's output folder is created (default `Results`). |
| `--names-only` | Check and, if needed, correct the archive's file naming without rendering anything. |
| `--tolerance <N>` | Per-pixel difference (summed over R+G+B, 0–765) below which a pixel does not count as wrong (default `3`). |
| `--keep-antialiasing` | Report every differing pixel as real, instead of separating out ones two rasterizers can legitimately disagree about (see [Antialiasing](mds/ImplementationDetails.md#antialiasing)). |
| `--crops <N>` | How many worst-region crops to save per differing map, `0` for as many as it takes to cover every difference (default `0`). |
| `--crop-size <N>` | Side length of a cropped region, in pixels (default `128`). |
| `--zoom <N>` | Width a cropped region is enlarged to, in pixels (default `512`). |
| `--overview <N>` | Width the whole side-by-side image is scaled down to, in pixels, `0` for full size (default `2000`). |
| `--filter <TEXT>` | Only run maps whose name contains this text. |

```bash
cargo build --release
./target/release/mauro benchmark run benchmarks/benchmark_ISOM_10k_3_px_m.zip
```

Resolution and frame are not options here: they are always read back out of
the archive's own `info.txt`, written by `mauro benchmark create` when the archive
was made, so a run can't silently drift from the resolution and frame the
reference images were actually drawn at.

Each run gets its own timestamped folder under `Results/`, holding
`results.txt` (a table of how much each map differs, worst first),
`predictions/` (the rendered maps), and `differences/` (side-by-side images
and crops for every map with a real, non-antialiasing difference). Exit
codes: `0` success, `1` a usage or archive problem, `2` a map failed to
render.

Below are the first entries of the `results.txt` of a run produced against the
ISSprOM 2019 symbol set at 6 pixels per meter: the worst maps are reported at
the top, so this is where to look first. For what each column means, see
[Running a benchmark archive](mds/ImplementationDetails.md#running-a-benchmark-archive).

```
   real  antialiasing    wrong  largest  mean error of wrong px  map
-------  ------------  -------  -------  ----------------------  --------------------------------------------------
0.0156%       1.5679%  1.5836%       35             7.56 ± 4.15  079__area_404_Rough_open_land_with_scattered_trees
0.0148%       2.7276%  2.7424%       70            11.05 ± 7.59  076__area_402_Open_land_with_scattered_trees
0.0147%       1.9598%  1.9745%       40             7.93 ± 4.36  107__area_501.3_Paved_area_with_scattered_trees
0.0022%       0.8021%  0.8042%      765           45.77 ± 50.07  131__line_512.1_Bridge__minimum_width
0.0007%       4.4276%  4.4283%      127            17.91 ± 8.16  067__area_308_Marsh
```

![Expected, predicted and diff crop from a real map, showing antialiasing in orange and a real error in red](mds/assets/real_error.png)
*A crop from `differences/` on a real map: expected (left), predicted (middle), and the diff (right), where orange is just antialiasing — not a bug — and the red cluster is a real error, a pixel one renderer drew and the other did not.*

### `mauro dem`

Reconstructs the shape of the ground from a map's contour lines: works out
which way is downhill across every contour (from slope lines, closed hills,
cliffs, and a simulated "rain drop" flow where nothing else decides), assigns
each contour a height, and interpolates them into an elevation raster.

```
mauro dem [OPTIONS] <map-file> [output.tif]
```

| Option | Meaning |
| --- | --- |
| `<map-file>` | The map to read: `.omap`/`.xmap`, or an OCAD `.ocd` file. |
| `[output.tif]` | File name of the elevation TIFF (only the name is used; it always goes into the run folder). Defaults to the map's name with `.tif`. |
| `--results <DIR>` | Where the run's timestamped folder is created (default `Results`). |
| `--config <FILE>` | The algorithm's ~35 tunable parameters (default `config/contours_to_raster.conf`). |
| `--equidistance <M>` | Vertical distance between two adjacent contours, in meters (default `5`). |
| `--create_svg` | Also write one diagnostic SVG per stage of the algorithm, plus PNG previews of the result. |

```bash
./target/release/mauro dem maps/contours_to_altitude_map_1.omap --create_svg
```

Each run writes into `Results/contours_to_raster_YYYY_MM_DD__hh_mm_ss/`. The
TIFF holds single-band 32-bit float elevations in meters, relative to an
arbitrary zero (contours alone don't say how high the lowest one is); when
the map is georeferenced it is a proper GeoTIFF, resampled north-up. The
`maps/contours_to_altitude_map_*.omap` files are small test maps for it.

The algorithm, every parameter, and every diagnostic file are specified in
**[Contours-to-Raster.md](mds/Contours-to-Raster.md)**;
[Contours-to-Raster-Overview.md](mds/Contours-to-Raster-Overview.md) is a
short, implementation-free mathematical account of the same thing.

Exit codes: `0` success, `1` a usage error, `2` the map cannot be read, `3`
the config file cannot be read or parsed, `4` an output cannot be written (or
a Step 1 geometry error), `5` an unresolvable gravity conflict (Steps 2–4).

### `mauro dem-eval`

Scores a predicted elevation GeoTIFF — such as `mauro dem`'s — against
a ground-truth one. The prediction is resampled onto the ground truth's grid,
and since a DEM reconstructed from contours is only known up to an additive
constant, that constant is removed before measuring.

```
mauro dem-eval [--results <DIR>] <ground_truth.tif> <prediction.tif>
```

Each run writes into `Results/dem_evaluation_YYYY_MM_DD__hh_mm_ss/`:
`metrics.txt` (MSE, RMSE, MAE), `error_abs.png` and `error_signed.png` (maps
of the error), and `error_histogram.png`.

Exit codes: `0` success, `1` a usage error, `2` the ground truth cannot be
read, `3` the prediction cannot be read, `4` the two cannot be compared
(different or missing CRS, or no overlapping pixel with a value in both),
`5` an output cannot be written.

### `mauro osm`

Converts OpenStreetMap data into a Mapper map, drawn to an orienteering
standard or like openstreetmap.org.

```
mauro osm [--standard issprom|isom|osm] [--bbox min_lon,min_lat,max_lon,max_lat | --around lat,lon [--size 1km]] <osm-file> [omap-file]
mauro osm --download (--bbox ... | --around lat,lon [--size 1km]) [--save-osm area.osm] [--overpass-url URL] [--max-area 25] [--standard ...] <omap-file>
```

The area is a box (`--bbox`, in OpenStreetMap's order: west, south, east,
north), or a square `--size` on a side (`2km`, `500m`, or metres; 1 km by
default) centred on a point (`--around lat,lon`, latitude first as a map app
copies it). Without either, the whole file is converted.

With `--download` the data comes from OpenStreetMap itself, through the
[Overpass API](https://wiki.openstreetmap.org/wiki/Overpass_API)
(`overpass-api.de` by default, or `--overpass-url`), and the only file named
is the map to write. The query asks for everything in the area, the
multipolygons reaching into it whole (a park crossing the edge is closed
before it is cut), and, with `--bus` or `--train`, the bus and train routes
with their route masters; not the boundaries or the cycle and hiking routes
passing through, which would be most of the download. A server too busy to
answer is asked again twice, after 5 and 15 seconds. `--save-osm` keeps what
was downloaded, to convert again offline. The public servers are shared, so
an area over `--max-area` km² (25 by default) is refused: for a larger one,
convert from an extract (e.g. [Geofabrik](https://download.geofabrik.de/)).

```bash
mauro osm --download --around 44.4939,11.3431 --size 2km --save-osm piazza.osm piazza.omap
```

Every map credits OpenStreetMap's contributors in its notes (Map > Notes in
Mapper), as the data's licence, the
[ODbL](https://www.openstreetmap.org/copyright), asks.

| `--standard` | symbol set | scale |
| --- | --- | --- |
| `issprom` (default) | ISSprOM 2019-2, sprint | 1:4000 |
| `isom` | ISOM 2017-2, forest | 1:10000 |
| `osm` | openstreetmap-carto (see [below](#openstreetmaporgs-look)) | by `--details` |

With `issprom` or `isom` the map holds the standard's whole symbol set,
as `maps/ISSprOM_4k.omap` and `maps/ISOM_10k.omap` have it (Mapper's own sets;
the sprint one brought to ISSprOM 2019-2 by `maps/tools/issprom_2019_2.py`),
and every feature it can place drawn with it.

The sprint set also carries, after the standard's own symbols, a few which are
**not ISSprOM 2019-2's but accepted by it**: what the standard allows without
defining it, as clubs draw it (520.1.90, a boundary line of an area that shall
not be entered 0.14 mm wide where 520 asks for at least 0.1 mm; 532.6.90, a
narrow stairway closed at its start; 113.1.90 and 210.1.90, a single dot of
broken and of stony ground placed by the mapper, where ISSprOM has only the
areas of randomly placed dots, as ISOM 2017-2 allows for its stony ground:
"also point symbol (single dots) can be used"). Their codes end in 90 or more, their
names say `NOT STANDARD`, and a map's symbol becomes one of them only where a
symbol map says so (`mot_symbols::accepted`); they are kept as few as can be.
Anything that shows the symbols has to show them apart from the standard's.

Both sets end with the club's three **work symbols** (Ori to-do #14), which are
not part of the map but what the mappers draw for themselves while they make it:
901 Gauge dot, a purple dot 0.4 mm across to check a gap against the least width
of many things; 902 Contour survey line, a red line 0.10 mm wide (in a red of
its own, "Red for work symbols", on top of every colour); 903 Gate that can be
opened, the crossing point in blue. They are the same size in both sets, and are
hidden in them (`is_hidden`), so a map has them hidden until its mapper shows
them. Their names say `WORK`, and a map's symbol becomes one only by its code in
a map of the set's own, or where a symbol map says so (`mot_symbols::work`). A
world map keeps their objects, at its finest level only, whether the map has
them hidden or shown; they are never drawn, and the conversion leaves them out
of whatever it does with the map's other objects (adapting, cutting, the land).
`maps/tools/work_symbols.py` adds them to a set.

Its colours are the IOF's, in their order, but for one: the outline of the
footpaths and tracks drawn as lines (501.6, 501.16, 505, 505.11, and Mapper's
footprints of before) is a black of its own under the paved areas, so a paved
area covers it where a path runs into or across it, as mappers using OCAD cut it
by hand. The paths' infill stays above, so where two paths meet each still
covers the other's outline.

The **stairway (532) and the footpaths are drawn as wide as they are**: ISSprOM
gives them a minimum width only (0.4 mm for a stairway; 0.35 mm, a footprint of
1.4 m, for 505, whose colour is "the same as for the symbol Paved area (501)"),
and maps draw them at widths of their own. So each is one symbol whose every
object has its own width in a world map (`mot_symbols::free_width`,
`TileObject::width`), not Mapper's footprints: the stairway, and four footpaths,
one for each brown and border, from 0.35 mm to 2.5 mm (a footprint of 10 m; a
wider way is a paved area): 501.6 and 501.16, paved in the brown of light and of
heavy traffic, and 505 (Mapper's 505.1) and 505.11, unpaved (dashed borders) in
the same two (`mot_symbols::FOOTPATHS`; 505.11, which Mapper's set has not, is
the set's last symbol). Mapper's other footprints (532.7–532.9, 501.7–501.9,
501.17–501.19, 505.2) are deprecated: kept for the objects stored with them, and
a map's symbol of their code becomes the one they are now, as wide as it was
(`SymbolEntry::replaced_by`).

The features:

- buildings (521) — houses wall to wall, or mapped less than 0.5 m apart,
  joined into one block with no outline between them — roofs and carports as
  canopies (522), and porticoes —
  walkways tagged `covered=arcade` or `colonnade` — as 4 m canopies cut out of
  the building they run under;
- in ISSprOM, paved streets as one paved area (light traffic 501.5, heavy
  501.11 for primary and secondary roads) as wide as each street: its
  `width`, or `lanes` at 3.25 m, or what is usual for its kind, plus 1.5 m
  pavements where its `sidewalk` tags say, or on both sides of a street in
  town where they say nothing; paths and unpaved roads as Mapper's footprints
  (`501.6` for a paved footway, 501.7–501.9 and 501.18–501.19 for roads, `505`
  and 505.2, 506, 507: a Mapper file has no width of its own for each object,
  and a world map stores each as the footpath it is, as wide); in ISOM, ISOM's
  road lines (502 to 507); stairways (532);
- squares, pedestrian areas, parkings and platforms as paved areas;
- water, watercourses and marshes; woods (405, or by `wood:density`), scrub,
  parks as open land with scattered trees (402) with their lawns as open land,
  fields, orchards and vineyards; sand and bare rock;
- walls and fences, impassable unless a `height` under 1.5 m says
  otherwise; hedges, railways, power lines, cliffs;
- residential, commercial, industrial land, allotments, cemeteries,
  farmyards and private gardens as areas that shall not be entered (520);
- towers, cairns and memorials, springs and fountains, landmark trees.

The rules start from the cross-reference tables Mapper ships for
OpenStreetMap. Where areas overlap, a smaller one is cut out of the larger
one it lies on (a wood out of a park, a park out of residential land), since
a standard's colour table would otherwise hide it. Nothing underground,
no names, no ordinary street trees. OpenStreetMap does not say how runnable
a wood is or whether a wall can be crossed, and has no contours: the map is
a base for field work, together with an orthophoto from
[`mauro ortho`](#mauro-ortho), not a finished map. The other options
below belong to `--standard osm`; given with another standard, they are a
usage error.

```bash
mauro osm --bbox 11.348,44.481,11.358,44.487 bologna.osm margherita.omap
mauro osm --standard isom --bbox 11.33,44.47,11.37,44.50 bologna.osm colli.omap
```

#### openstreetmap.org's look

With `--standard osm` the map looks like
[openstreetmap.org](https://www.openstreetmap.org)'s Standard map at one of
the zooms 13 to 17: the symbol set (colours, road casings, path dashes, landcover, buildings,
water, railways, barriers, trees) is transcribed from
[openstreetmap-carto](https://github.com/gravitystorm/openstreetmap-carto),
one carto pixel being 0.28 mm on the paper, along with what carto shows at
that zoom and what it leaves out. Labels and POI icons are not drawn.

```
mauro osm --standard osm [--bbox min_lon,min_lat,max_lon,max_lat] [--details 0-4] [--bus 13,19,...] [--gtfs feed.zip [--day weekday|saturday|sunday | --date YYYYMMDD]] [--max-headway N] [--train S1,S2A,MEX,...] [--maps areas.csv [--areas-single-color]] [--drinking-water] [--legend] <osm-file> [omap-file]
```

| Option | Meaning |
| --- | --- |
| `<osm-file>` | OpenStreetMap XML, as the openstreetmap.org export, Overpass or `osmium` write it. |
| `[omap-file]` | Output map. Defaults to the input name with `.omap`. |
| `--bbox` | Only convert this area, in degrees. Without it the whole extract is converted. |
| `--details` | How much the map shows, and at which scale (default `3`, see below). |
| `--bus` | Draw these bus lines, by number (e.g. `13,19,27`): each in its own colour, its stops as circles, its number at both ends of the route. `all` draws every bus line of the GTFS feeds (or, with none, of the OSM file) that reaches the map. |
| `--bus-exclude` | Leave out these bus lines from those `--bus` selects, e.g. `--bus all --bus-exclude N1,N2,FBP`. |
| `--gtfs` | Take lines from this GTFS feed (`.zip` or unpacked folder) before the OSM file's own route relations. Repeatable: each line comes from the first feed that has it, e.g. TPER's bus network and its Marconi Express feed together. A line's own GTFS colour is kept for train lines (white, which TPER gives every bus, counts as none). |
| `--max-headway` | Leave out the bus lines that run less often than once every this many minutes between 10:00 and 16:00 (the "ogni N min" on the map), and those from a GTFS feed with no trips then at all. E.g. `--bus all --max-headway 15` keeps the frequent urban network. |
| `--day` | The kind of day the GTFS headways are counted on: `weekday` (the default), `saturday` or `sunday` (which holidays run like). The day taken is the one of that kind — a Wednesday for `weekday` — the first feed runs the most services on, from `calendar.txt`, or from `calendar_dates.txt` for a feed that lists its days one by one. GTFS lines with no trip at all that day are left out, and the legend says whose frequencies it gives (`feriali`, `il sabato`, `festivi`). |
| `--date` | The exact day (`YYYYMMDD`) the GTFS headways are counted on, instead of `--day`. |
| `--train` | Draw these train lines (also light rail, tram and monorail — e.g. `S1,S2A,MEX` for Bologna's suburban lines and the Marconi Express), from the OSM file's route relations: wider than a bus line, with larger stations, in the line's own colour where OSM gives one. |
| `--bundle-width` | The widest a bundle of lines sharing a street may be, in carto pixels (0.28 mm each; default 12). Wider, and its lines are drawn thinner. |
| `--stop-merge` | How close two stops may be on the paper, in mm, before they are drawn as one (default 3): the two sides of a street become one bar. |
| `--maps` | Draw the areas of an event's maps over everything, from a CSV table with one vertex a row: `map_id,map_number,map_name,area,vertex,latitude,longitude,stroke_color,stroke_alpha,fill_color,fill_alpha,kind` (only `map_name`, `latitude` and `longitude` are required; a map without colours is given one). Each map gets two symbols: one for its area (the outline over a tint) and one for its name. The name goes inside the area wherever it fits whole, turned along a long thin area if needed, and otherwise just beside the area, clear of the other maps and names. `kind` is `area` (the default), `forbidden` — a zone out of bounds, drawn like carto's military land: 45° hatching in its fill colour inside its outline, with no name on the map — or `start` / `finish`, a single point each, drawn as ISOM's triangle and double circle (7 mm) in the stroke colour. Forbidden zones, start and finish appear in the legend by their `map_name`. |
| `--areas-single-color` | Draw every area of `--maps` in black — opaque outlines and names, a faint black tint inside — ignoring the colours in the table; forbidden zones, start and finish in a course's overprint purple (`#a626ff`), to stand out. |
| `--drinking-water` | Mark the drinking water sources — `amenity=drinking_water` or `water_point`, and any node tagged `drinking_water=yes` (taps, springs, fountains), unless tagged `drinking_water=no` — with ISOM 2017-2's refreshment point (713), a glass in a course's overprint purple, above everything else. |
| `--legend` | Add a legend under the map (in Italian): a sample of every symbol the map actually uses with what it means, bus and train lines first with their names. |

Lines sharing a street are drawn side by side on it, like on a transit map:
every route is matched to OpenStreetMap's streets (or tracks, for trains),
the lines on each stretch laid out across it in the order of their numbers,
the band never wider than `--bundle-width`, and a stop drawn as one white
bar across the whole band. A stop of the way back on a parallel street (where
a one-way system sends the line) goes across whichever band runs there; one
on no band at all is a circle, the line's own or, shared by several lines, a
dark one. Stops closer than `--stop-merge` are one bar (or circle): beside
it, a dark arrow on each stop's side of the street points the way the buses
stopping there run, read from the direction the GTFS trip or the OSM route
relation serving it travels, and at a terminus, where buses arrive and leave
from one stop, two arrows side by side.

A line's number goes beside its terminus, and beside the line just inside
the edge where the edge of the map cuts it: in the nearest spot that covers
no line, stop, arrow or other number, up to 25 mm away (or, where there is
none, the one covering least, never another number if it can help it). Along each bus line, every 120 mm or so, is written how
often it runs — `ogni 8 min` — on average between 10:00 and 16:00: from a
GTFS feed, the trips of the direction drawn that leave their first stop in
those hours on one day (`--day`, a working day by default); from OpenStreetMap, a route's `interval` tag
where it has one. These texts turn with the line, and are moved along it
off stops, numbers and each other. A line is drawn once: the route of its main variant (the OSM relation
with the most members, or the GTFS shape most trips follow), plus the
stretches where its main variant in the other direction runs more than 30 m
away from it — the other half of a circular line, a branch, a one-way
system's parallel street — with the stops of both. For Bologna,
TPER publishes its network as GTFS on its
[open data portal](https://solweb.tper.it/web/tools/open-data/open-data.aspx)
(`gommagtfsbo` for the buses, `gtfsmex` for the Marconi Express; CC BY 3.0
IT: a map made from them has to credit TPER):

```bash
mauro osm --standard osm --bus all --train S1,S2A,MEX \
  --gtfs gommagtfsbo_20261006.zip --gtfs gtfsmex_20260421.zip \
  --legend bologna.osm bologna.omap
```

`--details` picks one of carto's zooms, and draws it at a round scale near
that zoom's own (at Bologna's latitude zoom 16 is about 1:6100):

| `--details` | carto zoom | scale | shows, besides the main roads and landcover |
| --- | --- | --- | --- |
| `0` | 13 | 1:24 000 | residential streets, cycleways, tracks, railways |
| `1` | 14 | 1:17 000 | buildings, footways, service roads, parking |
| `2` | 15 | 1:10 000 | building and ground outlines, squares, path halos, city walls |
| `3` | 16 | 1:5 000 | driveways and parking aisles, walls and fences, trees, platforms |
| `4` | 17 | 1:2 500 | everything wider |

Bus and train lines, stops and numbers are as large on the paper at every
level. The map is georeferenced in the UTM zone of its centre, turned so
that true north is up. The tool prints the `mauro render -r` resolution at
which one carto pixel is one pixel of the rendering, as on
openstreetmap.org:

```bash
mauro osm --standard osm --bbox 11.3304,44.4848,11.3556,44.5028 bologna.osm piazza_maggiore.omap
mauro render -r 0.7143 -f 0 piazza_maggiore.omap
```

Exit codes: `0` success, `1` a usage error (an option of `--standard osm`
given with another standard, or an area over `--max-area`, among them), `2`
the OSM file or the GTFS feed could not be read, or held nothing to convert,
`3` the download failed, `4` the map (or the `--save-osm` file) could not be
written.

### `mauro ortho`

Downloads the aerial orthophoto of the ground a map covers and adds it to
the map as a georeferenced template, behind the map and every other
template, ready to draw over in Mapper.

```
mauro ortho [--service ID] [--pixel-size M] [--margin M] [--image FILE] <map-file> [output-map-file]
mauro ortho --service google|<tile service> [--zoom LEVEL] [--margin M] [--image FILE] <map-file> [output-map-file]
mauro ortho --list-services
```

The photos come straight from the national and regional mapping agencies'
own WMS services. Every one listed is open (no key, no account), and was
checked by hand: a photo of a known town fetched and looked at, what it
draws outside its own ground seen, its terms read. The service is picked by
where the map is: the first in `--list-services`'s order with photos of the
whole map, so a city's own photos come before its region's, a region's
before its country's. `--service` picks one by id instead.

| Where | Services |
| --- | --- |
| Italy | Emilia-Romagna, Veneto, Friuli Venezia Giulia, Alto Adige, Trentino, Liguria, Piemonte (2010; Torino 2023), Lazio, Abruzzo, Basilicata, Puglia, Sicilia, Sardegna; everywhere else the Geoportale Nazionale's 2012/2006 photos at 50 cm |
| Germany | All sixteen Länder (10–20 cm), Berlin's 2026 true orthophoto |
| Austria | Vorarlberg, Steiermark |
| Switzerland, Liechtenstein | swisstopo SWISSIMAGE |
| Benelux | Netherlands, Flanders, Wallonia, Brussels, Luxembourg |
| France, Monaco | IGN BD ORTHO |
| Iberia | Spain (PNOA), Portugal (mainland), Andorra |
| Central and eastern Europe | Poland, Czechia, Slovakia, Republika Srpska, Albania, Cyprus |
| Nordics | Helsinki |

Why not everywhere: what's left either needs a key or an account (Denmark,
Finland and Austria nationally, Sweden's official service, the German
federal one), is closed to anyone but partner agencies (Norway), forbids
downloading its photos (Toscana), is sold (Hungary), is broken (Lombardia's
server, Umbria's certificate), or could not be found or reached. Every
server has its own address, layer names, coordinate systems, limits and
terms, and its own quirks (photos of the sea in black, or white, or both
depending on the size asked for; capabilities documents cut short), none of
which can be guessed. A new one goes in `src/orthophoto_services.rs` once it
has been checked the same way.

For any map, wherever it is, `--service google` downloads Google's
satellite tiles instead. It is never picked by itself: Google's terms do not
license its imagery for download, so using it is on whoever does. Its detail
is a zoom level, `--zoom` (19 by default, about 0.3 m a pixel at the equator
and 0.21 m at Bologna's latitude), and the image is always in Web Mercator
(EPSG:3857), in whole 256-pixel tiles. Tiles are fetched four at a time and
a failed one is asked for again after 4 seconds, since Google turns away a
burst of requests for a while.

A city's own photos come the same way, as XYZ tiles asked for by name:
`--service it-bologna-2026` (or `-2025`) for the municipality of Bologna,
about 11 cm a pixel at its default zoom 20 (21 at most), © Comune di Bologna,
ODbL. `--list-services` lists them after the WMS services. They are not
picked by themselves either: their box is a rectangle round the city, and
its tiles outside the municipality are blank.

The map has to be a Mapper `.omap`/`.xmap`, georeferenced: placed on the
earth in a projected CRS, with the latitude and longitude Mapper keeps
beside it. The photo is asked for in the map's own CRS where the service
offers it; otherwise in Web Mercator (EPSG:3857) or latitude and longitude
(EPSG:4326), and Mapper reprojects it onto the map when it opens it. An
OCAD map has to be saved as `.omap` in Mapper first.

| Option | Default | Meaning |
| --- | --- | --- |
| `--service` | the best for the map's place | Which service to download from, by id. |
| `--list-services` | | Lists every service, best first, and exits. |
| `--pixel-size` | the service's own | The image's ground resolution, in meters. Not with `google`. |
| `--zoom` | the service's (`19` for Google) | With a tile service only (`--service google`, `it-bologna-2026`…): the tiles' zoom level, up to the service's highest (22 for Google, 21 for Bologna), each level up halving the pixel. |
| `--margin` | `50` | How far beyond the map's objects to download, in meters. |
| `--image` | `<map>_<service id>.jpg` | Where to write the image, beside the output map by default. Its world file (`.jgw`) goes beside it. |

The output map defaults to the input map, rewritten in place, and only its
template list and saved view change. The view is updated so the photo shows
when the map is opened, unless the map was saved with all templates hidden.
Running the tool again downloads the image again and leaves the templates
as they are. An image may have at most 300 megapixels (about 3.5 × 3.5 km
at 0.2 m) and 65 000 pixels a side, so a larger area is downloaded as
several images, as few as it takes, cut on whole tiles and numbered row by
row from the north-west corner (`<map>_<service id>_1.jpg`, `_2.jpg`, ...),
each with its world file and added as its own template; only one is held
in memory at a time. A map straddling two regions gets the one with photos of most
of it, with a warning, and black where it has none.

```bash
mauro ortho casalecchio.omap   # writes casalecchio_it-emilia-romagna-2023.jpg + .jgw and adds the template
```

The photos belong to the agency serving them, and the tool prints who to
credit and under which terms. Many are open data (CC BY 4.0, dl-de, Etalab
and the like), but not all: most of Italy's regional photos are AGEA's, all
rights reserved, which the region is only licensed to show, and some
services state no terms at all. Check them before publishing a map drawn
over a photo.

Exit codes: `0` success, `1` a usage error, `2` the map could not be read,
`3` the map is not georeferenced (or no service covering it offers a CRS
the photo can be placed in), `4` the image or the map could not be written,
`5` no service has photos of the map's ground, `6` the service could not be
reached or answered with something other than a photo.
### `mauro tiles build`

Converts maps into a MOT archive, the tiled world-map format of
`mds/MOT-Format.md` (a draft): one PMTiles file whose tiles, Web Mercator
`z/x/y`, hold the objects of every map that touches them, with the symbols
stored by id in a table (ISOM 2017-2 or ISSprOM 2019-2) instead of as definitions.

```
mauro tiles build [--standard auto|isom|issprom] [--zoom 14] [--min-zoom 0] [--grid-cm 5] [--buffer 0.03125] [--own-patterns] [--symbol-map FILE] [--report FILE] --output world.pmtiles <map-file>...
```

The maps are Mapper files (`.omap`, `.xmap`) or OCAD files (`.ocd`, converted
as `mauro render` converts them). Each must say where on the earth it is: a
Mapper file's geographic reference point, or an OCAD file's reference point in
a UTM zone; one that does not is skipped with a warning.

The symbols of a map are stored in the table of the standard it is drawn to:
`--standard auto` (the default) finds it for each map, from what the map says
and from which table's symbols its objects use; `isom` or `issprom` stores every
map in that one. An archive holds one symbol set, so maps of both give two
archives, written as the output name with `.isom` or `.issprom` before its
extension.

Maps whose codes are their own (a club's set, an older edition, ISSOM codes)
are matched first by a cross-reference table, `--symbol-map`. Each line names
a code of the maps (and, in quotes, the start of a name, for the symbols of that
code it fits) and the codes of the standard it may become: of those, the one of
the same kind (point, line, area) whose line is closest in width, so a road
becomes its footprint. A symbol drawn as wide as each object is (the stairway,
the footpaths) is as close at any width it draws; of several, the one whose
borders are dashed as the map's are or not, then whose middle is of the closest
colour, so a club's path is paved or not, of light or heavy traffic, as its map
draws it. `-` leaves the symbol out. Lines go under a
`[ISSprOM 2019-2]` or `[ISOM 2017-2]` section, and a map that says it is drawn
to that standard is matched by its codes only:

```text
[ISSprOM 2019-2]
501.2               512.3                   # Mapper 2019's multilevel stripes
501.0.5             501.6 501.16 505 505.11 # a path: by its borders and brown
602                 -
```

Each map must have a geographic reference point (`<ref_point_deg>`, which
Mapper writes for every georeferenced map); one without is skipped with a
warning. A symbol that is not in the table is stored as the closest one
(same code, the symbol it is a variant of, or the same name) or, where there
is none, its objects are dropped; both are warnings, with the number of
objects. Objects of hidden symbols and drawing aids are left out. Where the
map's symbol is not drawn like the standard's it is stored as, its objects are
adapted, each with a warning: cut where the two colour orders would hide what
the map shows (a paved area under a planter the map draws over it, a road the
map hides under a paved area, which then goes on as the area); reversed, for a
line whose symbol draws on one side of it (a tunnel entrance's triangles, a
fence's ticks) where the standard's draws on the other; moved aside, for a line
which draws nothing along its middle, where the standard's symbols stand further
from it than the map's (triangles on the line against triangles across it);
stored as an area, for a line whose symbol paints only its middle (a dark brown
band) where the standard's of that colour outlines it; made a small area, for a
point the standard has only as an area (a single dot of broken or stony ground:
ISSprOM has the areas only, of three dots at least), as the smallest square of
that area showing them, squares which overlap as one area (unless a symbol map
makes it the set's single dot, 113.1.90 or 210.1.90); and filled under, for a
line whose symbol paints its middle in a colour (a stairway in a paved brown)
where the standard's leaves it empty, with the standard's plain area of the
closest colour (one warning with the symbol it is stored as, where that is
another). All of it is worked out from the symbols themselves. A
projected reference point far outside its UTM zone is warned about too: the
map is placed where its geographic reference point says, which is then
probably not where it is. The nodes are stored on a grid of `--grid-cm`
centimetres, in tiles of zoom `--zoom` (14 is about 2 km wide).

`--report FILE` writes the warnings about symbols as JSON too, for a page to show
them: for each map, every symbol stored as another, left out or adapted, with
what its objects became (the table's id, code and name), how it was matched (the
symbol it is a variant of, the same name, or a line of the symbol map, which is
given), how many objects, and where up to 200 of them are (the middle and the box
of each, in degrees), spread over the map in an order along which one is usually
close to the next:

```json
{"maps":[{"path":"club.omap","standard":"ISSprOM 2019-2","notes":[
  {"text":"symbol 106.0 \"Earth bank\" stored as 104 \"Earth bank\" (line 28 of the symbol map): 37 objects",
   "symbol":{"index":12,"code":"106.0","name":"Earth bank"},
   "became":[{"id":3,"code":"104","name":"Earth bank"}],"how":"table","line":28,"objects":37,
   "samples":[{"at":[11.3431,44.4936],"bounds":[11.3430,44.4935,11.3432,44.4937]}]}]}]}
```

The levels from `--zoom` (the finest, where every object is kept as drawn)
up to `--min-zoom` (0 by default) are all written. A coarser level has only what the rules of
each symbol keep at that zoom (the zoom it appears at, a size under which an
object is too small to see, how far its line may be moved to have fewer nodes),
on a coarser grid, so a zoomed-out view reads a little of the archive instead of
all of it. The objects have the same ids at every level. Every level also has
the area each map covers (a rectangle in the map's own frame round the objects it
draws), so the levels too coarse for any symbol (below zoom 11 for ISOM) still
say where there is a map; the archive remembers which file each came from.

A tile holds the part of each object inside its box grown by `--buffer` (a
fraction of the tile's side, 1/32 by default, about 50 m at zoom 14), so a line
or a symbol at the edge is not cut short; the archive is about `(1 + 2 *
buffer)^2` times as big as with none. An object that crosses the box is cut,
its curves kept (each cut where it crosses the edge is the same curve inside): a line into pieces that say where they were cut,
an area into a ring closed along the edge, with the cut edges flagged. A line
whose symbol spaces dashes or symbols along its whole length (a dashed line, one
with symbols along it) is not cut but kept whole in every tile it crosses, as
Mapper's spacing depends on its length.

An area's fill pattern is drawn on the world's lattice (the UTM grid, square to
its north or turned as the mapper turned it), so that areas of one symbol from
two maps side by side continue into each other. `--own-patterns` keeps each
area's pattern where its map lays it out instead (from the object's pattern
origin, turned as Mapper draws it), dot for dot as in the map, for an archive
whose maps are edited with each area's pattern placed by hand. The tiles draw the
standard's pattern, which is the map's only where the two are one pattern: where
the standard's turned or moved is the map's (an offset along its lines) it is laid
out so; where nothing makes it the map's (an older set's boulder field, nine
triangles of other shapes on another lattice), an area of randomly placed
triangles or dots (113, 114, 208, 209, 210-212) is stored as the elements its map
draws, each the standard's single triangle (208.1, or 208.2 where larger) or dot
(113.1, 210.1) where it is and turned as it is, and the area is not stored; any
other is drawn with the standard's pattern, and a warning says so. ISSprOM's
single dots are not standard (113.1.90, 210.1.90), so its broken and stony ground
stay areas.

| Exit code | Meaning |
| --- | --- |
| 0 | Success. |
| 1 | Bad usage. |
| 2 | A map cannot be read, or none could be converted. |
| 4 | The archive cannot be written. |

### `mauro tiles query`

Says what a MOT archive holds around a place: the objects in an area, by
symbol, reading only the tiles the area touches.

```
mauro tiles query --around lat,lon [--size 1km] [--zoom Z] [--objects] <archive>
mauro tiles query --bbox min_lon,min_lat,max_lon,max_lat [--zoom Z] [--objects] <archive>
```

`--zoom` picks the level to read (the archive's finest by default): a coarser one
has only what its symbols' rules keep at that zoom, so it is smaller and shows a
larger area at a glance.

The output says which maps' coverage the area is in, by the file each was made
from (so a place that is mapped but empty is told from one that is not mapped),
and then has a line per symbol in the area (its code, its name and the
number of objects), or with `--objects` a line per object as well. An
object is counted when the box around its nodes in a tile touches the area, and
once, by its id, however many tiles it was cut across.

| Exit code | Meaning |
| --- | --- |
| 0 | Success (also for an area with nothing in it). |
| 1 | Bad usage. |
| 2 | The archive cannot be read, or holds another symbol set. |


### `mauro tiles serve`

Serves a MOT archive as a slippy map to look at in a browser, with the tiles
drawn by this crate's own renderer: a tile is turned back into a map (its
objects, with the symbols of ISOM 2017-2) and drawn as an `.omap` file is, so
it looks as Mapper draws the map.

```
mauro tiles serve [--host 127.0.0.1] [--port 8080] [--workers N] <archive>...
```

It prints the address it listens on (`--port 0` picks a free one) and serves
until stopped: the page at `/`, each layer's symbol set, zoom range and bounds at
`/info.json`, and tiles at `/tiles/{z}/{x}/{y}.png?size=P&layers=I,J&scale=S`,
drawn into P pixels (512), of the layers numbered (all by default), each at its
symbol set's own scale (1:10000 for ISOM, 1:4000 for ISSprOM), or all at 1:S.

An archive is a layer, a symbol set. With several (maps in ISOM and in ISSprOM,
say) the one named first has the highest priority: where two cover the same
ground only the higher shows, inside its coverage, and the lower shows elsewhere.
The page lists the layers, can switch each off, and says which hides which. A zoom finer than the archive's
finest is that level overzoomed; a coarser one, or an empty tile, is a
transparent image; where the zoom is too coarse for any symbol to appear, a tile
shows the area the maps cover, tinted, and over the symbols that area is an
outline. The page pans and zooms and can show the tile borders. Each layer is drawn
at the scale of its symbol set's reference map, where the symbols are as big
on the ground as on the maps (an ISOM map at 1:15000 has its symbols two
thirds the size on paper of one at 1:10000, the same on the ground), so a
tile looks as the maps do at every zoom. This is a tool to look at an
archive, not a server to expose: it listens on `127.0.0.1` unless told
otherwise.

| Exit code | Meaning |
| --- | --- |
| 0 | After `--help`. |
| 1 | Bad usage. |
| 2 | The archive cannot be read, or holds another symbol set. |
| 4 | The address cannot be used. |

### `mauro terrain`

Downloads the terrain model (DTM: the bare ground, without trees or
buildings) of the ground a map covers, as an elevation GeoTIFF in the map's
own CRS.

```
mauro terrain [--service ID] [--pixel-size M] [--margin M] [--output FILE] <map-file>
mauro terrain --list-services
```

The elevations come from open servers (no key, no account), each checked by
hand the way `mauro ortho`'s are. The service is picked by where the map is:
the first in `--list-services`'s order with elevations of the whole map.
Finer models come before coarser ones and newer surveys before older ones.
`--service` picks one by id instead.

| Id | Pixel | Covers |
| --- | --- | --- |
| `it-er-lidar-2025-26` | 0.5 m | Emilia-Romagna's 2025–26 LiDAR survey (under way) |
| `it-modena-2024` | 0.5 m | Modena (municipality), LiDAR |
| `it-er-lidar-2023-24` | 0.5 m | Emilia-Romagna's 2023–24 LiDAR survey, about half the region |
| `it-bologna-2023` | 0.5 m | Bologna (municipality), LiDAR |
| `it-er-lidar-2022` | 0.5 m | Emilia-Romagna's 2022 LiDAR survey |
| `it-er-dtm-5m` | 5 m | All of Emilia-Romagna |
| `it-lombardia-dtm-5m` | 5 m | All of Lombardia (2015: LiDAR along rivers and lakes, the topographic database elsewhere) |
| `it-piemonte-lidar-5m` | 5 m | All of Piemonte, LiDAR (2009–2011) |
| `it-tinitaly` | 10 m | All of Italy (INGV's TINITALY 1.1) |

Emilia-Romagna's and Lombardia's models come from the regions' ArcGIS
servers (`exportImage`), Piemonte's from the region's WCS 1.0.0 and
TINITALY from INGV's WCS 2.0.1 (`GetCoverage`). All reproject to the map's
CRS themselves. The region's LiDAR surveys are a patchwork: where none covers
all of a map, the tool says which ones cover how much of it, falls back to
the 5 m model, and `--service` downloads a partial one anyway (no data
where it has none). Left out on purpose: the region's narrow river-corridor
surveys, and the national 1 m LiDAR its server also offers, which is
licensed for institutional use only (and is the only 1 m LiDAR of Piemonte
and Lombardia: Lombardia's own surveys are CNR IRPI's, not to download).

The map may be a Mapper `.omap`/`.xmap` or an OCAD `.ocd`, georeferenced in
a projected CRS with an EPSG code. The area downloaded is the box around the
map's objects, `--margin` meters wider on every side, north-up in the map's
CRS. The GeoTIFF has one band of 32-bit float elevations in meters, `-9999`
(its `GDAL_NODATA`) where there are none, deflate-compressed, with plain
`ModelPixelScale`/`ModelTiepoint` georeferencing that every GIS reads. Since
it is in the same CRS as `mauro dem`'s output, `mauro dem-eval` can score
one against the other directly.

| Option | Default | Meaning |
| --- | --- | --- |
| `--service` | the best for the map's place | Which service to download from, by id. |
| `--list-services` | | Lists every service, best first, and exits. |
| `--pixel-size` | the model's own | The raster's ground resolution, in meters. |
| `--margin` | `50` | How far beyond the map's objects to download, in meters. |
| `--output`, `-o` | `<map>_<service id>.tif` | Where to write the GeoTIFF, beside the map by default. |

Tiles of up to 2000 × 2000 pixels are fetched four at a time. The raster is
held in memory whole, so it may have at most 80 megapixels: about
4.5 × 4.5 km at 0.5 m. A larger area is turned away with the `--pixel-size`
that would fit. At 0.5 m, a square kilometre takes about 15 seconds.

```bash
mauro terrain casalecchio.omap   # writes casalecchio_it-er-lidar-2023-24.tif (or whichever covers it)
mauro dem casalecchio.omap && mauro dem-eval casalecchio_it-er-lidar-2023-24.tif <dem output>.tif
```

The elevations belong to whoever serves them, and the tool prints who to
credit: the regions of Emilia-Romagna's, Lombardia's and Piemonte's models
are CC BY 4.0 according to their catalogues, and TINITALY is CC BY 4.0, to be cited as Tarquini et al. (2023),
doi:10.13127/tinitaly/1.1.

Exit codes: `0` success, `1` a usage error (an area too large for one
raster at that pixel size included), `2` the map could not be read, `3` the
map is not georeferenced in a projected CRS with an EPSG code, or has no
objects, `4` the GeoTIFF could not be written, `5` no service has
elevations of the map's ground, `6` the service could not be reached or
answered with something other than elevations.

### `mauro contours`

Draws the contour lines of a terrain model into a map, at a given
equidistance, with the map's own symbols: what `mauro dem` does, the other
way round.

```
mauro contours [--equidistance M] [--index N] [--form-lines] [--smooth M]
               [--min-length M] [--output FILE] <map-file> <dtm.tif>
```

The terrain model is an elevation GeoTIFF in the map's own CRS, such as the
one `mauro terrain` downloads for it; one in another CRS is turned away. The
map may be a Mapper `.omap`/`.xmap` or an OCAD `.ocd`, georeferenced in a
projected CRS with an EPSG code.

Contours are drawn at multiples of the equidistance with the map's contour
symbol (`101`), every `--index`th of them, counted from 0 m, with its index
contour (`102`), and with `--form-lines` a form line (`103`) halfway between
two contours. A map without the symbol a line needs is turned away; a map
with no index contour symbol takes `--index 0`. The model is blurred first
(a Gaussian, `--smooth` meters wide), so a LiDAR survey's every furrow does
not become a wiggle, then traced by marching squares; lines end where the
model has no elevations, and lines shorter than `--min-length` are left out.

The lines are drawn in blue, so they can be told from the map's own
contours. The map gets a colour named `generated_contours`, just above the
one its contours are drawn in, and a blue copy of each contour symbol the
lines need, with the same widths, dashes and code: `generated_contours`,
`generated_index_contours`, `generated_form_lines`. A later run reuses them.

The lines go into a map part of their own, `DTM contours, 5 m` (after the
equidistance), so they can be compared with the map's own contours, hidden
or deleted in one go. Running again at the same equidistance replaces that
part. Nothing else in the map changes: it is edited as text, like `mauro
ortho` adds its template. The map is written beside the original as
`<map>_contours.omap` unless `--output` names another `.omap` or `.xmap`,
which may be the map itself.

| Option | Default | Meaning |
| --- | --- | --- |
| `--equidistance`, `-e` | `5` | The vertical distance between two contours, in meters. |
| `--index` | `5` | Every how many contours one is an index contour; `0` for none. |
| `--form-lines` | | Draws form lines halfway between the contours. |
| `--smooth` | `2` | The blur's standard deviation, in meters on the ground; `0` for none. |
| `--min-length` | `20` | The shortest line drawn, in meters on the ground. |
| `--output`, `-o` | `<map>_contours.omap` | Where to write the map (`.omap` or `.xmap`). |

```bash
mauro terrain forest.omap   # writes forest_it-er-lidar-2023-24.tif (or whichever covers it)
mauro contours forest.omap forest_it-er-lidar-2023-24.tif --equidistance 2.5 --form-lines
```

Exit codes: `0` success, `1` a usage error (an output that is not an
`.omap` or `.xmap` file included), `2` the map could not be read, `3` the map
is not georeferenced in a projected CRS with an EPSG code, or has no symbol
for a line it needs, `4` the terrain model could not be read, is not in the
map's CRS, or has no elevations, `5` the map could not be written.

## Using it as a library

The crate is `maur_o`. Rendering a map takes one call:

```rust
use std::path::Path;
use maur_o::render::{render_map, save_pixmap, DEFAULT_FRAME, DEFAULT_RESOLUTION};

let drawn = render_map(Path::new("maps/forest_sample.omap"), DEFAULT_RESOLUTION, DEFAULT_FRAME)?;
println!("{} x {} m at 1:{}", drawn.ground_width, drawn.ground_height, drawn.scale_denominator);
save_pixmap(&drawn.pixmap, Path::new("forest_sample.png"))?;
```

Every public item is documented; `cargo doc --open` starts at the crate-level
overview, which explains how all the modules fit together.

## Development

```bash
cargo test --all-targets --locked                    # unit + integration tests
cargo test --doc --locked                            # doc tests
cargo fmt --all --check                              # formatting
cargo clippy --all-targets --locked -- -D warnings   # lints, warnings are errors
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --locked
```

These are exactly what CI runs (on Linux, macOS and Windows, plus a check on
the minimum supported Rust version, 1.88). See
[ImplementationDetails.md § Testing](mds/ImplementationDetails.md#testing) for
how the tests are organized.

## Implementation Details

MaUR-O reads the OpenOrienteering Mapper `.omap`/`.xmap` format and renders
it in pure Rust, with a dedicated crate for each concern (XML parsing, path
stroking and rasterization, font shaping...). An OCAD `.ocd` file is read by
converting it to that format first, following OpenOrienteering Mapper's own
importer and Purple Pen's; what such a file carries and the XML has no place
for — text on a path, a rectangle symbol's cell grid, a symbol switched off —
is reported rather than dropped silently. How closely its output matches
a ground-truth renderer, how the source is organized, and how the
benchmarking tools tell a real rendering bug from the noise two different
rasterizers' antialiasing produces, are documented in
**[ImplementationDetails.md](mds/ImplementationDetails.md)**.

All the longer documents live in [`mds/`](mds/):

| Document | What it covers |
| --- | --- |
| [ImplementationDetails.md](mds/ImplementationDetails.md) | Crate stack, source layout, benchmark archive format, antialiasing classification, testing. |
| [Contours-to-Raster.md](mds/Contours-to-Raster.md) | The full specification of `mauro dem`'s algorithm and parameters. |
| [Contours-to-Raster-Overview.md](mds/Contours-to-Raster-Overview.md) | A short, formal summary of the same algorithm. |
| [bug.md](mds/bug.md) | Known rendering differences against the ground-truth renderer, with pictures. |

## Known Limitations

No known bugs on the sample maps (`maps/city_sample.omap` and
`maps/forest_sample.omap`). There are a handful of minor, mostly cosmetic
differences on the ISOM/ISSprOM per-symbol benchmarks, and a few genuine
placement/shape bugs found on a private dataset of real maps — see
[bug.md](mds/bug.md) for all of them, with pictures.

<!-- Badge target. Replace with the crate link when you have it. -->
[crate]: https://crates.io/crates/maur-o
