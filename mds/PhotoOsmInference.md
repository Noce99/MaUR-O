# OpenStreetMap at inference: `mauro net photo image-to-map` with OSM

The "Later: OSM at inference" item of `mds/PhotoOsm.md`. A run trained with the OSM branch reads
`osm-classi.png` beside each photo; at inference there is no such file, so we draw it ourselves
from OpenStreetMap, for the photo's ground, **exactly as the dataset generator (CluMaIn) drew
it**. Planned on 2026-12-17, after `mot-format` and `random_map_dataset_creation` were merged into
master.

## Status

| Step | Where | State |
|---|---|---|
| 0. Runs carry the dataset's full `classes.json` | `trainings/PhotoUNet_2026_12_17__*` (by hand), `training.rs` (future runs) | done: by hand for the three runs (old file kept as `classes.reduced.json`); `PhotoClasses` reads and writes `symbol_set` and each class's `osm`, so new runs keep them |
| 1. Drawing OSM in classes, as a library | `src/osm_classes.rs` (`OsmClasses`) | done |
| 2. Pixel-exact check against the dataset | `osm_classes.rs` test (`#[ignore]`), CluMaIn's cells in `dataset/aereo_to_map/issprom_10000_osm/osm/` | done: 500 frames, 0 pixels differ (2026-12-17) |
| 3. The photo on the earth: world file + `.prj` | `src/world_file.rs`; `mauro ortho` writes a `.prj` | done |
| 4. Where OSM comes from | `src/bin/mauro/net_photo_image_to_map.rs` (`--osm`, `--osm-download`, `--osm-save`, `--overpass-url`, `--osm-grid`) | done |
| 5. Reading with OSM | `src/net/photo/predict.rs` (`draw_osm`, `predict_photo_with`; `--no-photo`, `--osm-image`) | done |
| 6. Flags, defaults, TUI, docs | binary, `config/defaults.toml`, `tests/data/defaults.toml`, `tui/screens/`, `README.md` | done |
| 7. Evaluation | dataset frames laid out as georeferenced photos; a real `mauro ortho` photo | first check done (below); a real photo with `--osm-download` to do |

## How CluMaIn drew `osm-classi.png`

`CluMaIn/src/server/dataset/osm.rs` (`draw`, `features`, `symbol`), on this crate's
`osm_orienteering` (`OSM_RULES`, `area_rule`, `line_rule`, `strip_rule`, `rule_code`) and
`mot_symbols::SymbolTable`, both now on master.

- **Data:** cells of 0.01° (`(floor(lon/0.01), floor(lat/0.01))`), every cell the frame's box
  reaches into. First from Overpass (`way(bb); rel(bb)[type=multipolygon]` with their nodes,
  `out body`), later cut out of Geofabrik's extracts the same way (every way and multipolygon
  whose box reaches into the cell, whole), written as Overpass answers. Kept in the dataset's
  cache folder, `osm/<col>_<row>.osm`; **not** in the dataset zip. Each frame's `osm.json` lists
  its cells and `osm_base`.
- **Class of a feature:** its rule id (`area_rule` / `line_rule` / `strip_rule`) → the class
  whose `osm` list (`classes.json`) has it. An **area of no class is drawn as background (0)**,
  covering what lies under it; a line of no class and every point are left out. Never `255`.
- **Order:** each feature's symbol (its code, a deprecated one as `replaced_by`), its order the
  symbol's colour (`top`, else `fill`, else `paint` for an area; `paint` for a line); drawn from
  the highest number (lowest colour) to the lowest, ties by symbol id, then by `(kind, osm id)`.
  A feature in several cells is drawn once.
- **Shapes:** areas (closed ways without `area=no`, multipolygon rings) filled even-odd; lines
  `2 · half_mm · ground_per_mm / pixel_m` px wide (at least 1), `half_mm` the symbol's
  `footprint` or else `width / 2`, `ground_per_mm = symbol_scale / 1000` (the set's reference
  scale: 4 m a mm for ISSprOM); strips (`strip_rule`) `width_m` wide; butt caps, round joins.
  tiny-skia, no antialiasing.
- **Geometry:** lon/lat → Web Mercator → the frame's pixel (`Frame::pixel_of`: turned by
  `rotation_deg`, `1 / cos(lat)` taken at the frame's middle).

## Steps

### 0. A run keeps the dataset's `classes.json` whole

The runs' `classes.json` kept only `background`, `classes` and `ignore`: not each class's `osm`,
the `osm_rules` nor the `symbol_set`, so a run could not draw its own OSM input. For the three
runs of 2026-12-17 the dataset's file (`dataset/aereo_to_map/issprom_10000_osm/classes.json`)
was copied in by hand, after checking their classes (index, name, colour) are the same.
`training.rs` will copy the dataset's file as it is; `PhotoClasses` will read `symbol_set` and
each class's `osm`. A run whose `classes.json` has no `osm` rules cannot read OSM (usage error).

### 1. `src/osm_classes.rs`

A port of CluMaIn's `draw` / `features` / `symbol`, with no network and no I/O:

- inputs: one or more `OsmData`, the standard (from `symbol_set`), its `SymbolTable`, rule id →
  class, the canvas size, the pixel size in metres, and a `Fn(lon, lat) -> (x, y)` placing a
  point on the canvas (so the same code draws a turned Mercator frame and a north-up UTM photo);
- output: one byte a pixel, the class;
- `ground_per_mm` from the set's reference scale, without opening an archive.

CluMaIn's own tests move here as unit tests (a building in class 1, a 9 m street, a fence left
out, a tunnel left out, a frame turned). Later CluMaIn calls `maur_o::osm_classes` instead of
its own copy (a change in that repo), so there is one implementation.

### 2. Pixel-exact check against the dataset (choice A)

The cells CluMaIn used are copied here from its server:
`$CLUMAIN_CACHE_DIR/dataset/<dataset id>/osm/*.osm` (`CLUMAIN_CACHE_DIR` is
`/home/enrico/CluMaIn/cache` in `deploy/clumain.service`; the dataset id is a hash, the folder
whose `osm/` has the cells, e.g. `1134_4449.osm`), into `dataset/aereo_to_map/issprom_10000_osm/osm/`.
An `#[ignore]` test redraws frames from their `metadata.json` (`center.mercator`,
`rotation_deg`, `side_m`, `pixels`) with the cells `osm.json` lists, and compares with
`osm-classi.png` **pixel for pixel**. The data being the same to the byte, any difference is
ours. 20–30 frames (about a hundred cells) are enough; spread over the dataset, not one place.

### 3. The photo on the earth: world file + `.prj`

The world file says where the photo's pixels are (an affine: pixel size, the two rotation
terms, the first pixel's centre) but not in which CRS. That comes from the **`.prj` beside the
photo** (`photo.prj` for `photo.jpg`): the CRS as WKT, as GDAL and QGIS write it. No `--crs`
flag.

Reading it, by what it says rather than by its name:

- an `AUTHORITY["EPSG","<n>"]` / `ID["EPSG",<n>]` of the whole CRS, where there is one;
- else a `GEOGCS` alone (WGS 84 / ETRS89 / GRS 1980) → lon/lat in degrees (4326);
- else `PROJECTION["Mercator_Auxiliary_Sphere"]` / `Popular_Visualisation_Pseudo_Mercator` /
  `Mercator_1SP` on a sphere → Web Mercator (3857);
- else `Transverse_Mercator` with `scale_factor 0.9996`, `false_easting 500000`, `false_northing`
  0 (north) or 10 000 000 (south) and a `central_meridian` of `6·zone − 183` → UTM `zone`, on a
  WGS 84, ETRS89 or GRS 1980 datum (RDN2008 / UTM 32N, Italy's regional orthophotos, is one);
- anything else (Gauss-Boaga, Lambert, …) is a usage error naming what was read.

The projections are those already here (`osm_convert::utm`/`utm_inverse`,
`orthophoto::web_mercator`). ETRS89 and WGS 84 are taken as one (under a metre). With OSM asked
for, a photo without a world file or a `.prj` is a usage error.

`mauro ortho` writes a `.jgw` but no `.prj`: it gets one too (its CRS is the map's, or
3857/4326), so its photos read with OSM as they come.

Once the photo is on the earth, the written `.omap` can be georeferenced too, instead of local
coordinates around the photo's middle (a separate, optional piece).

### 4. Where OSM comes from (flags of `image-to-map`)

- `--osm <file.osm>`: OSM data from a file (offline; the tests use it);
- `--osm-download`: asked of Overpass for the photo's box in lon/lat plus a margin
  (`osm_download.rs`'s query, the HTTP in the binary with `ureq`, as `mauro osm --download`);
  `--osm-save <file>` keeps what was downloaded. Our query asks for more (nodes, `out meta`)
  than CluMaIn's; the drawing is the same, points being left out;
- `--osm-grid <png>`: a ready grid of classes (a frame's `osm-classi.png`), the size of the
  photo, to check `predict.rs` on the validation frames apart from steps 1–3.

### 5. `predict.rs`

- OSM is drawn on the grid the photo is **read** on: after it is resampled to the run's
  `ground_resolution`, so that line widths in pixels are those of training. Each pixel's
  lon/lat: the resampled pixel → the photo's pixel → the world file → the `.prj`'s CRS → lon/lat;
  the placing function of step 1 is the inverse (lon/lat → CRS → world file⁻¹ → resampled pixel).
- `predict_photo` takes the OSM grid as an option, cut into the same tiles as the photo, one-hot
  as `data.rs` does it (7 channels, all zero where off), passed to `forward_with` with each
  tile's `Inputs`.
- Three modes: photo + OSM, photo only (today's default), OSM only (`--no-photo`: the photo, or
  its world file and `.prj`, still give the grid).
- OSM on a run without the OSM branch, or without `osm` rules in its `classes.json`: usage error.
- `--osm-classes-image <png>`: the OSM input as drawn, in the classes' colours.

### 6. Flags, defaults, TUI, docs

As `CLAUDE.md` asks: defaults in `config/defaults.toml` and `tests/data/defaults.toml`, the
screen `tui/screens/net_photo_image_to_map.rs`, the module's doc comment, `exit_meaning`,
`README.md`'s Usage, the status of `mds/PhotoOsm.md`. Integration tests offline only (`--osm`
with `tests/data/bologna_sample.osm`, a photo with a world file and a `.prj`).

### 7. Evaluation

On validation frames: `--osm-grid` with the dataset's own `osm-classi.png` against our drawing
(`--osm` with the copied cells): the same answers. Then the three modes scored against
`classi.png`, beside the run's own validation numbers and `osm_baseline.json`. Last, a real
photo of `mauro ortho` with `--osm-download`.

## First check of the whole way (2026-12-17)

Five frames of `issprom_10000_osm` (00001, 02500, 05000, 07500, 09999) laid out as photos on the
earth: `foto-google.jpg`, a `.jgw` in EPSG:3857 that is the frame's own turned grid, a `.prj`, and
the frame's cells merged into one `.osm`. Read by `PhotoUNet_2026_12_17__13_04_11` with
`--pixel-size 0.5`:

- `--osm photo.osm` against `--osm-grid osm-classi.png`: OpenStreetMap the same to the pixel on
  all five, and so the network's answers.
- Pixel accuracy against `classi.png` (mean of the five; they may be training frames, so this is
  a check that the way works, not a score): OSM copied 0.648, photo alone 0.766,
  photo + OSM 0.782, OSM alone 0.650.

A real photo (2026-12-17, GH200, CUDA): `mauro osm --download --around 44.3540,11.7140 --size
400m` (Imola's old town), `mauro ortho` (Emilia-Romagna 2023, 0.2 m, EPSG:32632, with its new
`.prj`), then `image-to-map` of `PhotoUNet_2026_12_17__13_04_11` with `--osm-download`: placed by
the `.jgw` and `.prj` (UTM 32N), resampled to 0.5 m (1033 × 1033), OpenStreetMap downloaded
(1008 ways) and drawn in line with the photo's streets. In this dense centre photo alone and
photo + OSM answer nearly the same (buildings 79 % / 78 %, paved 18 % / 20 %); OSM alone
follows OSM's courtyards (private 7.8 %). Two public Overpass mirrors (private.coffee,
kumi.systems) answered that box with a valid but **empty** document, which `mauro osm` and
`--osm-download` took as no data without a word: now `--osm-download` fails on it (exit code 3,
try again or another `--overpass-url`), `--osm` warns, and `mauro osm --download` warns.

Left: scoring on the validation frames by
mode (the run's `scores_by_source.csv` already does it for the photo modes).
