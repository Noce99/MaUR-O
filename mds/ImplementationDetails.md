# Implementation Details

This document covers what's specific to the Rust implementation: how its
crates fit together, how the source is laid out, and how the benchmarking
tools (see the main [README](../README.md#usage)) tell a genuine rendering
bug from an artifact of two rasterizers antialiasing the same edge
differently.

## Table of Contents

- [Crate stack](#crate-stack)
- [Source layout](#source-layout)
- [One map per symbol](#one-map-per-symbol)
- [Making a benchmark archive](#making-a-benchmark-archive)
- [Running a benchmark archive](#running-a-benchmark-archive)
- [Antialiasing](#antialiasing)
- [Testing](#testing)

## Crate stack

| Concern | Crate | Role |
| --- | --- | --- |
| XML parsing | `quick-xml` | Streams a map file's XML without building a DOM. |
| CLI args | `clap` | Argument parsing, `--help` and `--version` for `mauro` and each of its subcommands. |
| Image encode | `image` | Writes the final raster in whichever format the output suffix asks for. |
| Paths, stroking, rasterization | `tiny-skia` | Builds, strokes and fills the vector paths, and rasterizes them with antialiasing. |
| Font discovery | `fontdb` | Resolves a font family name to an actual font file, through the system's fontconfig on Linux. |
| Text shaping | `rustybuzz` | A pure-Rust HarfBuzz port; turns a string plus a font into positioned glyphs. |
| Glyph outlines | `ttf-parser` | Reads the glyph outlines `rustybuzz` shapes into paths `tiny-skia` can fill. (Pulled in through `rustybuzz`.) |
| Font resolution | `fontconfig` | Resolves a generic family name ("Sans Serif") the way Qt and Mapper do. Unix only, opened at runtime (`dlopen`), so it is not needed to build — see the [README](../README.md#fonts-and-fontconfig). |
| Archives | `zip` | Reads and writes benchmark archives, and GTFS feeds given as `.zip`. |
| Timestamps | `chrono` | The timestamped run folders and the dates recorded in `info.txt`. |
| Palette PNGs | `png` | Writes indexed (palette) PNGs — the `mauro benchmark run` diff images and `mauro dem`'s diagnostics — which `image` cannot. |
| Float TIFF | `tiff` | Writes `mauro dem`'s single-band 32-bit float elevation GeoTIFF, which `image`'s encoder cannot. |
| Contour geometry | `geo`, `geo-svg` | Polygon buffering and point-in-polygon for `mauro dem`; `geo-svg` draws its `--create_svg` diagnostics. |
| Scratch space | `tempfile` | The temporary folder a benchmark archive is unpacked into. |
| Terminal interface | `ratatui` (with its `crossterm`) | The interface a bare `mauro` opens in a terminal. Native-only like `ureq`, and only the binary uses it. |
| HTTP | `ureq` | `mauro ortho`'s and `mauro terrain`'s downloads from a mapping agency's WMS or an elevation server: blocking, rustls. Not built for wasm, and never used by the library itself. |

`fontdb` + `rustybuzz` + `ttf-parser` + `tiny-skia` is the same pipeline
[resvg](https://github.com/RazrFalcon/resvg) uses, which is what made text
rendering tractable here.

## Source layout

Everything is built on one data model — `map.rs`, what a map file says — and
every other module is a consumer of it. The crate-level documentation in
`src/lib.rs` (`cargo doc --open`) is the short, current overview; the tables
below go one file at a time.

### Reading and writing maps

| File | Contents |
| --- | --- |
| `map.rs` | The data model read from a map file. `Symbol` is a Rust enum over the five symbol kinds — line, area, point, text, combined — each carrying its own copy of the fields common to all of them (`name`, `is_rotatable`, ...), since a `PointSymbol` nested inside a `LineSymbol` (its dash/mid/start/end symbol) needs its own regardless of which symbol kind it sits inside. |
| `xml_reader.rs` | A `quick-xml`-based reader with a thin normalization layer so self-closing elements present as a start immediately followed by an end token, which keeps the parsing logic in `map.rs` simple regardless of how a particular file spells an empty element. |
| `xml_writer.rs` | Writes a map file — the only maps this project writes are ones it has just generated. For `all_symbols` the colours and symbols go out as the source file's own bytes rather than as anything this project reassembles, so nothing a symbol holds and the renderer ignores can be lost on the way. For `osm_convert` with carto's look, which has no source file, `color_element`, `symbol_element` and `georeferencing_element` write them from the `map.rs` model; with a standard, they are the reference map's own bytes, like `all_symbols`'. |
| `ocd.rs` | Reads OCAD's binary `.ocd` format (versions 6 to 12 and 2018) by converting it into the `map.rs` model, following Mapper's and Purple Pen's importers. What OCAD stores and Mapper's format has no place for is reported, not silently dropped. |
| `ocd_crs.rs` | Turns the coordinate-system number an OCAD file carries into an EPSG code, so its georeferencing survives the conversion. |

### Rendering

| File | Contents |
| --- | --- |
| `qbezier.rs` | The curve-offset algorithm line borders are built from: shifting a cubic Bézier segment sideways by a constant distance without changing its degree. Ported from Qt so borders match Mapper pixel for pixel, and covered by its own unit tests. |
| `geometry.rs` | Path flattening, extents, slicing, tangents, and `shift_coordinates` (built on `qbezier.rs`). Pure arithmetic, no rendering backend involved — the part of the renderer held to an *exact* standard, and it's covered by unit tests checking specific geometric invariants (extents of capped/joined strokes, offset direction, slice round-trips) rather than just "it compiles." |
| `renderer.rs` | Turns objects into paths and draws them: dash groups, mid symbols, area fill patterns (line and point), and the colour-priority draw order. Builds an internal `Path` IR (not `tiny_skia::Path` directly) so `geometry.rs` stays backend-independent; converts to `tiny_skia` only at paint time. |
| `text.rs` | Font loading, shaping and glyph layout, split out from `renderer.rs` since it is a distinct concern. Lays out text at a large internal font size and scales down. |
| `render.rs` | The map-file-to-pixel-buffer step (`render_map`, `render_map_window`), split out so `mauro render` and `mauro benchmark run` render a map by the same code rather than by two copies of it. |
| `svg.rs` | Writes the renderer's own renderables out as SVG paths instead of rasterizing them — what `mauro render` does for a `.svg` output. |

### Benchmarking

| File | Contents |
| --- | --- |
| `all_symbols.rs` | Makes one map per symbol of a symbol set, each carrying a grid of test objects. The suites this project measures itself on are built out of these, and it *uses* the renderer: a cell of the grid is as wide as what its object draws, so laying the grid out means building every object's renderables to measure them. See [One map per symbol](#one-map-per-symbol). |
| `naming.rs` | The naming rules a benchmark archive has to follow, and how to repair an archive which breaks them. |
| `archive_info.rs` | Reads back the `info.txt` `mauro benchmark create` writes into an archive, so `mauro benchmark run` always uses the resolution and frame the reference images were drawn at. |
| `differences.rs` | Compares two rendered images and writes the difference report `mauro benchmark run` produces. Also measures the per-map error the results table reports, and classifies each differing pixel into one two rasterizers can legitimately disagree about and one they cannot, see [Antialiasing](#antialiasing). |
| `progress.rs` | The `tqdm`-style progress bar the long stages draw, and the colour their headings use. Falls back to plain lines when the output is not a terminal. |
| `report.rs` | Word wrapping for the plain text files a run writes, which are read in whatever opens a `.txt` and so arrive already folded. |

### Contours to elevation

A fairly literal implementation of [Contours-to-Raster.md](Contours-to-Raster.md),
one file per step; read that document first.

| File | Contents |
| --- | --- |
| `contour_symbols.rs` | Classifies a map's symbols into the four families the algorithm uses: Contours, Slope Lines, Jumps and Heavy Objects. |
| `contour_geometry.rs` | Appendices 1 and 2: Bézier to equally spaced `LineString`, and `LineString` to buffered polygon. |
| `gravity_model.rs` | Step 1's data model: per-contour evidence of which side is downhill. |
| `contour_raster.rs` | The Contour Raster and its reserved pixel values, plus Appendix 4's pixel walk. |
| `step1_extract.rs` … `step4_elevation.rs` | Steps 1 to 4, in order; `step3_rain_drop.rs` is also the Rain Drop Production engine the other steps share. |
| `step5_gravity_raster.rs`, `step5_elevation_raster.rs` | Step 5: the per-pixel downhill field, then the elevation raster that follows it, and the TIFF writer. |
| `geotiff.rs` | Georeferencing for the elevation raster: affine transform and GeoTIFF tags. |
| `contours_to_raster_config.rs` | The ~35 tunable parameters, read from `config/contours_to_raster.conf` (a hand-rolled `key = value` format). |
| `contours_to_raster_svg.rs` | The `--create_svg` diagnostic files, one per stage. |
| `dem_from_contours.rs` | Steps 1 to 5 in memory, on an already-parsed map, with a progress callback and no files — the library entry point for embedding the algorithm (e.g. in a WebAssembly build). |
| `dem_geo_tiff_evaluator.rs` | Scores a predicted DEM GeoTIFF against a ground-truth one (`mauro dem-eval`). |
| `dem.rs` | Shades a DEM (hillshading and similar) so terrain can be seen; downstream of the pipeline, not part of it. |

### Other consumers of the map model

| File | Contents |
| --- | --- |
| `course.rs` | Lays a course over a map: start triangle, control circles, connecting lines, numbers. |
| `overprint.rs` | Draws a course onto a picture of a map in a random look (sizes, colour, opacity, blend, fonts, description table, forbidden areas, print effects), with a mask of what it drew: the overprint network's synthetic positives. |
| `runnability.rs` | Turns a map into a grid of running speeds. |
| `route.rs` | Searches a runnability grid for the fastest route between two points. |
| `snap.rs` | What a control can be placed on: the point features near a spot, and what the feature there is called. |
| `stats.rs` | Counts what a map holds: objects, symbols used, line lengths, areas. |
| `validate.rs` | Checks a map against a mapping standard (ISOM, ISSprOM). |

### OpenStreetMap to map

| File | Contents |
| --- | --- |
| `osm.rs` | Reads OpenStreetMap XML (`.osm`): nodes, ways, relations, tags; joins multipolygon rings split over several ways. |
| `osm_style.rs` | The openstreetmap-carto look at zooms 13 to 17 (the `--details` levels) as a Mapper symbol set — the colour table in carto's layer order, road casings and fills, path dashes, landcover — and the rules picking a symbol from a feature's tags. |
| `osm_download.rs` | What `mauro osm --download` asks the Overpass API for an area — the query (everything in the box, multipolygons and, for `--bus`/`--train`, transit routes whole; no boundaries or other routes), the error remark an answer may carry, the `--around`/`--size` parsing — with no network access: `mauro osm` does the HTTP. |
| `osm_orienteering.rs` | ISSprOM 2019-2 and ISOM 2017-2 for OpenStreetMap: the standard's symbol set, read verbatim from the reference map in `maps/` (embedded with `include_str!`), and the rules picking a symbol code from a feature's tags. |
| `osm_classes.rs` | OpenStreetMap drawn in a photo dataset's classes, one byte a pixel, exactly as CluMaIn drew each frame's `osm-classi.png` (`osm_orienteering`'s rules, the rule→class lists of `classes.json`, the symbols' colour order and widths from `mot_symbols`, tiny-skia without antialiasing); the caller says where each point falls. An ignored test redraws a dataset's frames from its cells, to the pixel. |
| `osm_convert.rs` | Projects OpenStreetMap data into UTM turned to true north, clips it to a bounding box, and writes the map with the symbols of an `OsmRules`: carto's `osm_style`, or a standard's `osm_orienteering`. Land cover a standard's colour table would hide is cut out of the larger areas it lies on, and ways the rules draw as strips (streets at their real width, porticoes) are buffered into areas, joined, and where they say so cut out of the buildings they run under (`geo`'s buffer and boolean operations). |
| `bus.rs` | Bus and train lines — route, stops, colour and midday headway of each line's main variant — read from OpenStreetMap route relations, or for buses from a GTFS feed (zip or folder), whose calendar and timetable give the headway. |
| `bundle.rs` | Lines sharing a street laid out side by side: routes matched to the street and rail network, a fixed left-to-right order carried along each bundle, offsets smoothed where a bundle changes, the band capped in width, stops as one bar across it. Pure geometry on the paper, independent of OSM. |
| `map_areas.rs` | The areas of an event's maps, read from a CSV table (`--maps`): outlines, names, forbidden zones, start and finish. |
| `mot.rs` | MOT, the tiled world-map format (draft, `MOT-Format.md`): Web Mercator tile addressing, the integer grid, and the tile payload codec (objects sorted by symbol, delta/varint nodes in separate streams). Pure: no maps, no files. |
| `mot_convert.rs` | Makes MOT tiles from a `Map`: places it on the earth as Mapper does (paper to its UTM grid by the georeferencing, then off it by the projection; from its geographic anchor for another CRS), turns its coordinates to Mercator, maps its symbols to the layer's table, orders objects along a Z-order curve for their ids, and stores each in every tile it touches, cut to the tile's box plus a buffer (an area's pattern origin moved by whole periods of its patterns to beside it), and builds the coarser zoom levels by the symbols' rules (`convert_levels`). Also the area a map covers (a box in the map's frame round its objects, trimmed of strays), stored in every level as an object of `COVERAGE_SYMBOL`. |
| `mot_clip.rs` | Cutting paths to a tile's box, pure geometry: cutting a line into pieces and a ring along the box's edge (with the cut edges flagged), curves kept (each cut where it crosses the edge) or flattened first; flattening and thinning for the coarser levels. |
| `mot_symbols.rs` | A MOT layer's symbol table (ISOM 2017-2 or ISSprOM 2019-2, built from the shipped reference maps, and the detection of which a map is drawn to) the closest-symbol rule (same code, the symbol it is a variant of, or the same name), and each symbol's zoom rule (the zoom it appears at, a size under which it is too small to see, how far its line may be thinned). |
| `mot_history.rs` | The history of a MOT map, pure: the changesets (`ChangeLog`, time → changeset), and a tile's versions (`VersionedTile`): applying a changeset's adds, removes and replaces, the tile as of a changeset, undoing a changeset as a new one, and the head (a plain tile payload) and the history sidecar as bytes. No archive, no authors. |
| `mot_render.rs` | Draws a MOT tile with the crate's renderer: turns its objects back into a `Map` with the ISOM symbols, in paper millimetres at the scale asked for (a Mercator meter is `1 / cos(latitude)` ground meters, at the latitude of the tile holding the data, so every view of it is on one paper), every fill pattern laid out from the object's pattern origin and turned with the map, and paints the window of the tile asked for, which may be a part of it (overzoom), and the coverage areas (tinted or only outlined, the edges a tile cut not drawn); `coverage_mask` and `composite` stack layers by priority, each hiding the ones below inside its coverage. |
| `mot_archive.rs` | MOT tiles in a PMTiles v3 archive (the `pmtiles` crate, gzip per tile, the layer's symbol set, grid, zoom range and the file each coverage came from in the metadata), and reading a tile or a box back. Native only. |

### Orthophotos and terrain

| File | Contents |
| --- | --- |
| `world_file.rs` | Where a raster is on the earth: its world file (an affine, turned too) and its `.prj` (WKT 1 or 2, read by EPSG code or by ellipsoid, method and parameters: longitude and latitude, Web Mercator, UTM), each pixel to and from longitude and latitude; `Crs::to_wkt` for the `.prj` `mauro ortho` writes. |
| `orthophoto.rs` | What an orthophoto WMS is asked for: a map's place in degrees, the CRS to ask in (the map's own, else Web Mercator or WGS84), its footprint there, the north-up pixel grid and its tiles, `GetMap`/`GetCapabilities` URLs (WMS 1.1.1 or 1.3.0), capabilities parsing, the coverage test, the world file. No network access. |
| `mapillary.rs` | What Mapillary's image search is asked for and what it answers: an area cut into boxes under its size limit and full boxes quartered, the search URL, the answer read into images (worked-out position and heading preferred), the filters, thinning along a sequence, spreading over an area, and what a photo's folder, the index and the credits say. No network access. |
| `mapillary_download.rs` | The HTTP `mapillary.rs` leaves out (native builds only): a `Client` with the access token searches an area (boxes quartered while full) and downloads photos into a folder each, several at once, rectified, record last; waits where Mapillary asks to slow down, asks again where a request fails, and tells a `Listener` what it does, which can stop it within a request. For `mauro street` and any other program. |
| `rectify.rs` | A street-level photo's camera (OpenSfM's: spherical, perspective or fisheye, its rotation and lens) and level pinhole views drawn out of its picture: a panorama's views round the compass, a photo's widest level view that its picture covers. |
| `orthophoto_services.rs` | The hand-checked list of open orthophoto WMS services across Europe, best first. |
| `terrain.rs` | What an elevation server is asked for: `exportImage` (ArcGIS) and `GetCoverage` (WCS 2.0.1) requests in the map's own CRS, the axis labels a WCS may want, the tile size, reading a server's error, and the elevation raster the tiles are resampled into (through each tile's own georeferencing) and written out as a float GeoTIFF. No network access. |
| `terrain_services.rs` | The hand-checked list of open elevation services (Emilia-Romagna's LiDAR surveys and 5 m DTM, INGV's TINITALY, Kartverket's 1 m model of Norway), best first. |
| `contour_lines.rs` | Contour lines from an elevation raster (`mauro contours`): a no-data-aware Gaussian blur, the levels and which are index contours or form lines, marching squares chained into open and closed lines, Douglas–Peucker, the map's contour symbols by code, and the lines added to a Mapper file as a map part of their own by editing its text. |
| `image_template.rs` | Adds a georeferenced image to a Mapper file as its bottom-most template, by editing the file's text: the template list's `count` and `first_front_template`, and the saved view's `<ref template>` indices. |

### Binaries

Each one is a thin CLI over the library, documented in its own top-of-file doc
comment:

| File | Contents |
| --- | --- |
| `bin/mauro/main.rs` | The `mauro` executable: parses the command line and hands it to the subcommand's module below — or, given no arguments in a terminal, opens the terminal interface. |
| `bin/mauro/defaults.rs` | Every option's default, read from `config/defaults.toml` and applied to the clap parser at run time (`defaults::command()`), and written back by the TUI's Ctrl+D. |
| `bin/mauro/tui/` | The terminal interface: `home.rs` (the list of tools), `form.rs` (the form every screen is: fields whose help, defaults and accepted values come from clap, coloured default/changed/wrong, and the screen around it with the picker beside it), `screens/` (one per subcommand, with what each can tell before running: a map's size, an area's, the services covering a map, an archive's contents), `job.rs` (runs a built command line as a child `mauro`, its output and progress bars shown live), `widgets.rs` (text input, file and folder picker). A screen only builds a command line, checked with the same clap parser, so it cannot do what the CLI cannot. |
| `bin/mauro/jobs.rs` | The job folders long jobs report through (`net::monitor`): where they live, making one (`create`, with the machine and the Slurm job), starting a detached one for the TUI (`start`), listing and reading them back. |
| `bin/mauro/job_run.rs` | `mauro job run`: runs a training in the foreground as a job (a batch script's), its output copied into the job's `output.log`, and writes down a run which ended without saying so as failed. |
| `bin/mauro/render.rs` | `mauro render`: renders a single map to an image or SVG. |
| `bin/mauro/benchmark_create.rs` | `mauro benchmark create`: builds a benchmark archive: collects the maps, has a ground-truth renderer draw the reference images, and names everything the way `mauro benchmark run` expects. See [Making a benchmark archive](#making-a-benchmark-archive). |
| `bin/mauro/benchmark_run.rs` | `mauro benchmark run`: runs a whole benchmark suite out of a zip archive, see [Running a benchmark archive](#running-a-benchmark-archive). |
| `bin/mauro/dem.rs` | `mauro dem`: runs the contour-to-elevation pipeline on one map. |
| `bin/mauro/dem_eval.rs` | `mauro dem-eval`: scores a predicted DEM against a ground truth. |
| `bin/mauro/osm.rs` | `mauro osm`: converts an `.osm` file, or the data of an area downloaded from the Overpass API (`--download`, over `ureq`), into an `.omap`, drawn to ISSprOM (the default), ISOM or carto (`--standard`). |
| `bin/mauro/ortho.rs` | `mauro ortho`: downloads a map's orthophoto tile by tile and adds it to the map as a template. |
| `bin/mauro/street.rs`, `bin/mauro/secrets.rs` | `mauro street`: its options, the area, the filters, the progress bars and the exit codes around `mapillary_download`'s search and download, a folder each; the access token read from the environment or `config/secrets.toml` (git-ignored), never the command line. |
| `bin/mauro/terrain.rs` | `mauro terrain`: probes the services covering a map, downloads the best one's elevations tile by tile and writes them as one GeoTIFF. |
| `bin/mauro/tiles_build.rs` | Converts maps into a MOT archive. |
| `bin/mauro/tiles_query.rs` | Lists the objects of a MOT archive around a place, by symbol. |
| `bin/mauro/tiles_serve.rs`, `bin/mauro/tiles_serve.html` | A std-only HTTP server for one or more MOT archives (layers, highest priority first), drawing and stacking tiles on request with `mot_render`, and the one-page slippy-map viewer it serves. |
| `bin/mauro/net_dataset.rs` | `mauro net dataset`: generates a dataset of random maps with their images and labels. |
| `bin/mauro/net_grid_to_map.rs` | `mauro net grid-to-map`: turns a label grid back into a map. |
| `bin/mauro/net_train.rs` | `mauro net train`: trains the U-Net, or with `--model tree` the tree network (`net/tree.rs`, `net/tree_training.rs`). |
| `bin/mauro/net_photo_train.rs` | `mauro net photo train`: trains the photo network, a U-Net on a pretrained ResNet (`net/photo/`), on a dataset of aerial photos and their classes, and of OpenStreetMap's classes where it has them (`net/photo/osm.rs`, `osm_augment.rs`). |
| `bin/mauro/net_overprint_show.rs` | `mauro net overprint show`: draws courses onto clean maps of OrMaI's overprint dataset (`net/overprint/`), writing each map, its mask and the look. |
| `bin/mauro/net_overprint_train.rs` | `mauro net overprint train`: trains `overprint/has_course` (`net/overprint/net.rs`, `batches.rs`, `training.rs`) on real and drawn courses, then chooses its threshold on val and scores test (`net/overprint/evaluate.rs`). |
| `bin/mauro/net_terrain_show.rs` | `mauro net terrain show`: draws samples of OrMaI's terrain mask dataset (`net/terrain/data.rs`) changed by random recipes (`net/terrain/augment.rs`), writing each sample, its mask and an overlay. |
| `bin/mauro/net_terrain_train.rs` | `mauro net terrain train`: trains `terrain/is_terrain` (`net/terrain/net.rs`, a U-Net) on samples made fresh by `augment.rs` (`batches.rs`, `training.rs`), then scores its best epoch: IoU and border within 1 mm (`net/terrain/evaluate.rs`). |
| `bin/mauro/net_terrain_image_to_mask.rs` | `mauro net terrain image-to-mask`: reads pictures with a terrain run and writes each answer as OrMaI's mask shapes (`net/terrain/shapes.rs`, `predict.rs`), to be proposed on `/label/mask`. |
| `bin/mauro/net_photo_image_to_map.rs` | `mauro net photo image-to-map`: reads an aerial photo with a trained photo run (`net/photo/predict.rs`, tiled) and writes a simplified map, one area symbol per class. |
| `bin/mauro/net_image_to_map.rs` | `mauro net image-to-map`: reads a picture back into a map. |
| `bin/mauro/net_show_batches.rs` | `mauro net show-batches`: draws the batches a run is trained on. |
| `bin/mauro/net_describe.rs` | `mauro net describe`: writes the networks' architectures (`net/describe.rs`) into the versioned `networks/` folder (`net/registry.rs`), or with `--check` says whether it is up to date. |

## One map per symbol

`maur_o::all_symbols` takes a symbol set and writes one map per symbol of it,
each with a grid of objects drawn with that symbol alone, and a `.txt` next
to it saying what is in each cell of the grid. It has no CLI of its own —
`mauro benchmark create` calls it whenever it is pointed at a single map file
rather than a folder (see [Making a benchmark archive](#making-a-benchmark-archive)).

A line symbol gets a straight line, a closed polygonal square, a closed
bezier circle, an open bezier S and an open zigzag, at 5, 50 and 100 m on the
ground, plus a pair of lines around its minimum length. An area symbol gets a
square and a circle at each of the eight rotations of its fill pattern, a
square with a hole and a five-pointed star, plus a pair of squares around its
minimum area. A point symbol gets one object per rotation, a text symbol a
sample text per rotation, and a combined symbol the shapes of every
personality it contains.

The grid is what makes this more than a loop: a column is as wide as the
widest thing in it, and how wide an object is means how wide it *draws* —
line width, symbol elements and all. So the layout runs the renderer over
every object to measure it, and a generated map is laid out by the same code
which draws it.

## Making a benchmark archive

An archive is maps plus what a ground-truth renderer draws from them (see
the [`mauro benchmark create` usage](../README.md#mauro-benchmark-create) for its CLI
options). The naming rules below apply regardless of source — spaces become
underscores, and the ordinals are handed out from zero. Internally, an
archive looks like this:

```
benchmarks/benchmark_forest_sample_3_px_m.zip
    benchmark_forest_sample_3_px_m/info.txt        what the archive is and how it was made
    benchmark_forest_sample_3_px_m/maps/           the maps
    benchmark_forest_sample_3_px_m/expected/       one reference image per map
    benchmark_forest_sample_3_px_m/index/          what is on each generated map
```

The resolution is folded into the default archive name since an archive is
only ground truth for the resolution it was drawn at, and a folder often
ends up with more than one; the containing folder is gitignored, since an
archive is a few hundred megabytes of maps which are usually not ours to
distribute. `-r` and `-f` are what the archive is ground truth for:
reference images drawn with a 50 m frame line up with nothing drawn with a
20 m one, so `info.txt` records both, along with the renderer, its version,
the source and the date. `mauro benchmark run` has no `-r`/`-f` of its own — it always
reads them back out of `info.txt`, so a run can't drift from the resolution
and frame the reference images were actually drawn at.

A map the renderer cannot draw is left out rather than put in without a
reference image: the ordinals are handed out after the rendering, so what is
left has no hole in it, and `info.txt` says which maps went missing and why.

`index/` is only there for a generated suite: it is the companion
description `maur_o::all_symbols` writes for each map, saying which symbol the
map is for and what each row and column of its grid is. Nothing reads it —
it is for whoever is looking at a difference and wants to know what they are
looking at.

## Running a benchmark archive

`mauro benchmark run` takes a whole suite as a single zip file (see the
[`mauro benchmark run` usage](../README.md#mauro-benchmark-run) for its CLI options). The archive
holds a `maps/` folder of `.omap` files and an `expected/` folder with one
reference image per map, either at its top level or under a single folder:

```
maps/000__001_line_101_Contour.omap        expected/000__001_line_101_Contour.png
maps/001__002_point_101.1_Slope_line.omap  expected/001__002_point_101.1_Slope_line.png
```

Every name starts with a zero padded ordinal, then `__`, then a name free of
spaces. The ordinals run from zero upwards with no hole and no repeat, all
padded to the same width, so that the suite sorts the same way as text as it
does as numbers — sorted as text, `01_a` otherwise comes before `100_a`
comes before `02_a`.

An archive which breaks the rules is not rejected: a corrected copy is
written next to it as `<name>_corrected.zip` and the run carries on with the
corrected names. What each name should have been, and why, goes into
`naming.txt` in the run folder — a suite whose ordinals are all one off is a
few hundred near-identical lines, which is a file, not a thing to scroll
past — and the terminal gets one line saying how many there were and where
they are. Nothing is invented: a map with no reference image, or a reference
image with no map, is reported and left alone.

The run announces its three stages — checking the names, rendering, and
comparing — and draws a `tqdm`-style progress bar through the two long ones,
so a couple of hundred maps say how far along they are and how long they
have left rather than scrolling a line per map.

Each run goes into its own timestamped folder, so runs do not overwrite each
other; alongside the `results.txt`/`predictions/`/`differences/` the
[`mauro benchmark run` usage](../README.md#mauro-benchmark-run) already mentions, it also holds:

```
Results/<archive name>_YYYY_MM_DD__hh_mm_ss/
    info.txt       what the run was asked to do: every setting, with what it means
    naming.txt     every naming problem and its fix, when there were any
```

`results.txt` is the table worth keeping from a run, sorted by its first
column, worst first, so the maps worth looking at are at the top:

```
   real  antialiasing    wrong  largest  mean error of wrong px  map
-------  ------------  -------  -------  ----------------------  ---------------------------
0.0331%       0.4888%  0.5219%       33             8.60 ± 5.35  082__083_area_406.1_Vegetat.
0.0269%       0.7087%  0.7356%      126           27.74 ± 20.02  003__004_text_102.1_Contour.
0.0000%       1.4199%  1.4199%      570           45.88 ± 38.40  108__109_line_502_Wide_road
0.0000%       0.8091%  0.8091%      259           43.65 ± 38.33  000__001_line_101_Contour
```

The error of a pixel is its difference summed over red, green and blue, so
it runs from 0 to 765 — the measure `--tolerance` is given in. A pixel is
*wrong* when its error is above it, and `wrong` counts those over the union
of the two images, so a size mismatch counts as wrong everywhere. Why `wrong`
is further split into `real` and `antialiasing` is explained next.

`mean error of wrong px` is over the wrong pixels of both kinds, so it
mostly says how far apart the two rasterizers are along an edge. Every pixel
at or below the tolerance is left out of it. An average over all pixels
would instead mostly measure how much blank paper a map has, since the two
renderings agree on all of it; pixels outside the overlap count as wrong but
have no error to measure, so they are not in the average either. It reads
`n/a` where no pixel was wrong at all.

`info.txt` records the settings the run used — resolution, frame, tolerance,
crops, crop size, zoom, overview, filter — each with a paragraph on what it
does and what changing it would mean, so a table read months later still
says which measurement it is.

A `differences/` folder holds, for each pair which differs:

```
side_by_side.png       both images whole, expected left, predicted right
diff.png               black where they agree, red where they do not
crop_01_2888x1352.png  the worst region: expected, predicted and diff, enlarged
crop_02_2856x1432.png  the second worst region, and so on
```

There are as many crops as it takes to cover **every** difference, worst
region first, and their names carry the top left corner of the region so it
can be found again in the full size images.

`Results/` is git-ignored and created on demand.

## Antialiasing

Almost every wrong pixel in a benchmark suite is an edge that **both**
renderers drew and disagreed about the coverage of, and there are enough of
them to bury the handful that mean something. That's the problem this
classification solves: it separates the edge noise from the differences
actually worth a human looking at.

Along an edge a pixel's colour is a blend of what lies on either side, mixed
in proportion to how much of the pixel the shape covers, and two rasterizers
work that coverage out differently. So a pixel counts as `antialiasing` when
**both** renderings have a colour step in the 3×3 window around it — when
both of them drew an edge there. Requiring it of both is what carries the
weight: where only one has an edge, one of them drew something the other did
not. Everything else is `real`: a missing symbol, an extra mark, a shape
well out of place, an area filled in the wrong colour, or a rendering of the
wrong size.

An earlier version of this asked something stricter, and it is worth
recording why it failed. Since a coverage disagreement can only remix
colours that are both present, each image's colour ought to lie inside the
range the other takes in the window. That reads well and does not work: it
needs the colours being mixed to be *visible* nearby, and a map is full of
features thinner than a pixel. At a road's casing the edge pixels come out
59% asphalt, 24% white and 17% black — from a gap of white paper narrower
than one pixel, so pure white appears nowhere in the neighbourhood at any
window size, and the blend sits outside the range of everything on either
side of it. That test reported road casings across a quarter of the suite as
real differences.

The classification decides what you actually look at: `real` pixels alone
choose which regions get cropped out, `antialiasing` ones are drawn dim
orange rather than red in `diff.png`, and a pair whose every difference is
antialiasing gets no folder in `differences/` at all. On a 169-map suite
that turns 168 folders into 36 and 171 MB into 24 MB; the contour map's 52
crops become none at all, and what is left at the top of the table is the
text maps whose metrics genuinely differ.

Three limits, all worth knowing:

- **A shape drawn under a pixel out of place has exactly the signature of a
  coverage disagreement**, and no local test can separate them. The 3×3
  window is therefore also the statement of how much positional disagreement
  is forgiven: one pixel, about as far as either rasterizer spreads an edge.
- **A colour error confined to the pixels of an edge** is forgiven for the
  same reason. Over any area more than a pixel wide the interior has no edge
  in either image, so it is still reported.
- **A systematic bias** — every edge coming out lighter than the reference
  draws it — would land under `antialiasing` too. That is what the `wrong`
  column is still there for, and why the split is reported rather than the
  raw number replaced.

`--keep-antialiasing` turns the whole classification off and counts every
differing pixel as real — see [`mauro benchmark run`'s options](../README.md#mauro-benchmark-run).

`differences.rs`'s output was checked pixel-for-pixel against a companion
Python difference-report tool, on a 169-map suite: the same folders, the
same file names, and pixel-identical `diff.png`, crops and overviews. Two
things are equivalent rather than identical, and both are labelling rather
than measurement — the text in the grey bars is rasterized by `tiny-skia`
instead of FreeType, and the overview in `side_by_side.png` is scaled down
by the `image` crate's Lanczos filter instead of Pillow's (measured on a
downscaled overview: no pixel off by more than 7 per channel).

## Testing

```bash
cargo test --all-targets --locked     # unit + integration tests
cargo test --doc --locked             # doc tests (the example in lib.rs)
cargo test --test cli                 # one integration test file
cargo test <name>                     # tests whose name contains <name>
```

- **Unit tests** live next to the code they test, in `#[cfg(test)]` modules.
  Those for the pure-arithmetic modules (`geometry.rs`, `qbezier.rs`) check
  specific geometric invariants — extents, offset direction, slice
  round-trips — rather than just that something runs.
- **Integration tests** in `tests/` drive the **built `mauro` binary** through
  `assert_cmd` wherever the command line interface is the contract being
  tested: the exit codes are documented and scripted against, so a change to
  one of them is a breaking change no library-level test would notice.
  Others (`tests/ocd.rs`, `tests/route.rs`, ...) exercise library modules
  end to end.
- **Fixtures** are in `tests/data/`: small `.xmap` maps, an OpenStreetMap
  extract (`bologna_sample.osm`) and a GTFS feed (`gtfs_sample/`).
- **Regressions**: inputs that once crashed a tool, lost part of a map or
  gave a wrong answer are pinned in `tests/regressions.rs`, each as a small
  hand-written map holding just the thing that went wrong.

CI (`.github/workflows/ci.yml`) runs the tests on Linux, macOS and Windows,
plus `cargo fmt --check`, `cargo clippy -D warnings`, `cargo doc` with
warnings as errors (every public item must have a doc comment), and a build on
the minimum supported Rust version, 1.88.

The benchmarks themselves are not part of the test suite: they need an
external ground-truth renderer and maps that are not in the repository. How to
reproduce the public ones is in [bug.md](bug.md#tested-benchmarks).
