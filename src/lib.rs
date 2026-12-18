//! **Ma**p **U**tils in **R**ust for **O**rienteering.
//!
//! Everything here is built on one data model: an orienteering map, as
//! [OpenOrienteering Mapper](https://www.openorienteering.org/apps/mapper/)
//! writes it in an `.omap`/`.xmap` file. [`xml_reader`] parses a file into
//! [`map`] and [`xml_writer`] writes one back out; every other module is a
//! consumer of that model, and a new thing to do with a map is a new module
//! rather than a new parser.
//!
//! Rendering is the largest of those consumers: this crate draws a map to a
//! raster image, and measures how closely it does so. Everything is pure
//! Rust, with a dedicated crate for each concern — XML parsing, path stroking
//! and rasterization, font shaping — so a map can be drawn without Mapper
//! itself, Qt, or a graphical environment installed.
//!
//! # Beyond drawing
//!
//! [`ocd`] reads OCAD's own file format, so a map in it can be used like any
//! other. [`runnability`] answers a different question of the same model: not
//! what the map looks like, but how fast it is to run through, as a grid a
//! route can be searched over — and [`route`] searches it, for the way
//! between two controls that takes the least time. [`validate`] asks the
//! question a mapper asks: where does this map depart from the standard it
//! is drawn to? And [`dem`] shades a model of the ground, so that terrain
//! can be seen at all, while [`dem_geo_tiff_evaluator`] scores a predicted
//! one against a ground truth. [`course`] lays a course out over a map: where the
//! circles, the lines between them and the numbers beside them go;
//! [`overprint`] draws one onto a picture of a map, in a different look each
//! time, for a network to learn to find courses on. And
//! [`svg`] writes the same drawing the renderer makes out as vector paths
//! rather than pixels. [`stats`] counts what a map holds — its objects, the
//! symbols it uses, how far its lines run and how much ground it covers —
//! and [`snap`] says what is *at* a place on it, which is what a control
//! being placed needs to know.
//!
//! Mapper is both the inspiration and the yardstick. Its rendering rules are
//! what this crate reproduces: the drawing order a map's colours define, the
//! way a line symbol's dashes and border are laid out, how an area's fill
//! pattern is clipped. And since "close enough" is not something a renderer
//! can be asked about in the abstract, Mapper's own command line renderer is
//! the ground truth a whole suite of maps is scored against, image by image.
//!
//! It also goes the other way, from the world to a map: [`osm`] reads
//! OpenStreetMap data (which [`osm_download`] says how to ask the Overpass
//! API for, for an area), [`osm_orienteering`] says what each feature looks like
//! on an orienteering map drawn to ISSprOM or ISOM, [`osm_style`] what it
//! looks like on openstreetmap.org's own map, [`osm_classes`] draws it in the
//! classes of a photo dataset, as the photo network reads it beside a photo,
//! and [`osm_convert`] makes a
//! whole Mapper map out of the data and either — with, where asked, bus and train lines over it, which
//! [`bus`] reads from the same data or from a GTFS feed, and [`bundle`]
//! lays out side by side where they share a street, and the areas of an
//! event's maps, which [`map_areas`] reads from a list. And it brings the
//! world *under* a map: [`orthophoto`] says which aerial photo of a map's
//! ground to ask which WMS for ([`orthophoto_services`] lists them, across
//! Europe), [`world_file`] places a photo on the earth by its world file
//! and `.prj`, and [`image_template`] adds the
//! downloaded image to the map file as the template a mapper draws over;
//! [`terrain`] says which elevation model of its ground to ask which server
//! for ([`terrain_services`] lists them: LiDAR surveys, a national DTM), and
//! writes the downloaded tiles out as one elevation GeoTIFF, whose contour
//! lines [`contour_lines`] draws into the map, and whose slope [`slope_map`]
//! draws as a grey picture to put under it. [`mapillary`] says which
//! street-level photos of a map's ground to ask Mapillary for, and what
//! each one's position, heading and date are, for a dataset,
//! `mapillary_download` downloads them into a folder each (native builds
//! only), and [`rectify`] makes them level, undistorted views: a panorama
//! several.
//!
//! # A map of the world
//!
//! MOT is a compact tiled format for keeping every map of the world as one
//! map per symbol set (`mds/MOT-Format.md`, a draft). [`mot`] is its tile
//! addressing and payload codec, [`mot_symbols`] a layer's symbol table,
//! [`mot_adapt`] (with [`mot_cut`]) adapts a map's objects to the standard's
//! symbols, [`mot_land`] works out the land a map maps (its coverage) and fills
//! the white of its forest it leaves blank, [`mot_convert`] makes tiles from a
//! map, `mot_archive` keeps them in a
//! PMTiles file (native builds only), [`mot_render`] draws a tile with the
//! renderer that draws `.omap` files, and [`mot_history`] keeps the versions of a
//! tile's objects and the changesets that made them.
//!
//! # From contours to elevation
//!
//! A second, largely independent pipeline reconstructs the shape of the
//! ground from a map's contour lines, following the algorithm specified in
//! `mds/Contours-to-Raster.md`. [`contour_symbols`] sorts a map's symbols
//! into the families the algorithm reads; [`step1_extract`] builds the
//! [`contour_raster`] and the per-contour evidence of [`gravity_model`] (with
//! [`contour_geometry`] for the curve work); [`step2_obvious_gravity`] and
//! [`step3_rain_drop`] decide which side of every contour is downhill;
//! [`step4_elevation`] gives each contour a height; and
//! [`step5_gravity_raster`] and [`step5_elevation_raster`] spread those
//! heights into a raster, which [`geotiff`] places on the earth. Its
//! parameters come from [`contours_to_raster_config`], and
//! [`contours_to_raster_svg`] draws every stage for inspection. The
//! `mauro dem` tool runs it on a file; [`dem_from_contours`] runs it
//! in memory, on a map already read. [`ocd_crs`] is what lets an OCAD map's
//! georeferencing survive the trip.
//!
//! # Drawing a map
//!
//! [`render::render_map`] is the entire pipeline in one call — read the file,
//! build the renderables, rasterize them — and is what the `mauro render`
//! tool is built on. [`render::render_map_window`] does the same for one
//! rectangle of the map, given in map coordinates, instead of all of it:
//!
//! ```no_run
//! use std::path::Path;
//! use maur_o::render::{render_map, save_pixmap, DEFAULT_FRAME, DEFAULT_RESOLUTION};
//!
//! let drawn = render_map(
//!     Path::new("maps/forest_sample.omap"),
//!     DEFAULT_RESOLUTION,
//!     DEFAULT_FRAME,
//! )
//! .unwrap_or_else(|e| panic!("cannot draw the map: {e}"));
//!
//! println!("{} x {} m at 1:{}", drawn.ground_width, drawn.ground_height, drawn.scale_denominator);
//! save_pixmap(&drawn.pixmap, Path::new("forest_sample.png")).expect("cannot write the image");
//! ```
//!
//! Underneath it, [`xml_reader`] parses a file into the [`map`] data model,
//! [`renderer`] turns that model's objects into filled and stroked paths —
//! leaning on [`geometry`], [`qbezier`] and [`text`] for the hard parts — and
//! `tiny-skia` puts them on a pixel buffer.
//!
//! # Measuring a renderer
//!
//! The rest of the crate exists to answer "how close is it?", and to tell a
//! real rendering bug from the noise two different rasterizers make when they
//! draw the same edge. [`all_symbols`] takes a symbol set apart into one test
//! map per symbol and [`xml_writer`] writes them back out; [`naming`] keeps a
//! benchmark archive's files in an order everything agrees on; [`differences`]
//! compares a run's images against the reference ones and classifies every
//! pixel that disagrees; and [`archive_info`], [`progress`] and [`report`] are
//! the small pieces the `mauro benchmark create` and `mauro benchmark run` tools are assembled
//! from.
//!
//! # Generating maps
//!
//! The maps which exist are never enough, and never put a symbol next to the
//! symbol which breaks it. [`dataset`] generates new ones out of nothing but
//! an existing symbol set, and is what the `mauro net dataset` tool is
//! built on: [`symbol_kinds`] sorts a symbol set into what its symbols are
//! for and works out what may be drawn over what and still be seen,
//! [`layout`] divides a square of ground into cells with wandering
//! boundaries — which are then filled with the set's opaque areas, lined
//! along their sides, covered with see-through areas and scattered with
//! point symbols — [`path_builder`] turns a shape in meters into the
//! coordinates a file holds, and [`random`] is where every choice any of
//! them makes comes from — seeded by hand, so that a generated map can be
//! generated again.
//!
//! A generated map is also the one map whose answer is known, which makes a
//! folder of them a training set: [`ground_truth`] writes down what each
//! pixel of a generated map's image is, as the tensor a model is scored
//! against, out of the very decisions the map was drawn from;
//! [`line_truth`] and [`point_truth`] are the layers over it — the lines as a
//! yes-or-no per line symbol, the point symbols as a heatmap per symbol
//! peaking where each point is — rebuilt from the map file itself.
//! [`label_set`] says what the classes of those answers are: a class per
//! symbol, or — where a table comes with the set — the fewer things a
//! picture shows, a building as its fill and its outline, a road as a strip
//! of paved area and its borders, two symbols which look alike as one.
//!
//! # Reading an answer back
//!
//! [`vectorize`] closes the loop. An answer about a map — the labels a
//! dataset holds, or what a model said when it was shown the picture — is a
//! grid of symbols, and this turns that grid back into the map it describes:
//! the regions its cells form, as bezier paths with the corners rounded off
//! the staircase, drawn with an existing symbol set and written out by
//! [`xml_writer`]. It is what the `mauro net grid-to-map` tool is built on.
//! [`line_vector`] and [`point_vector`] do the same for the layers over the
//! ground: a line symbol's band thinned and traced into paths, a point
//! symbol's heatmap read at its peaks.
//! [`tree_vector`] is the same step for an answer which is already vector: a
//! tree of cuts, which it turns into polygons directly, with no grid between.
//! [`assemble`] comes before them where the classes are a table's parts:
//! it runs the table backwards on the grids, so a fill and the outline round
//! it are written as the one symbol that drew them, a strip of paved area
//! and its borders as a road of its width.
//!
//! # Answering for itself
//!
//! [`net`] is where the answer comes from when nobody wrote one down: a
//! U-Net shown a rendered map and asked which of the symbol set's opaque
//! areas each pixel is, trained on the folders [`dataset`] wrote and scored
//! against the tensors [`ground_truth`] holds. It is what the `train` and
//! `mauro net image-to-map` tools are built on, and the backend it is built against —
//! pure Rust by default, `--features wgpu` or `--features cuda` otherwise —
//! is a Cargo feature, since burn takes its backend as a type parameter.
//! [`net::photo`] is its other network, which reads aerial photos rather than
//! drawings: a U-Net on a ResNet pretrained on ImageNet, answering a class of
//! a simplified map for every pixel, behind `mauro net photo train`, and
//! read back into a map by `mauro net photo image-to-map`
//! ([`net::photo::predict`]). Where a dataset has OpenStreetMap's own idea
//! of the classes it reads that too, through a light branch of its own
//! ([`net::photo::osm`]), trained to read either input alone as well
//! ([`net::photo::osm_augment`]).

// Every public item carries a doc comment; this keeps it that way.
#![warn(missing_docs)]

pub mod all_symbols;
pub mod archive_info;
pub mod assemble;
pub mod bundle;
pub mod bus;
pub mod contour_geometry;
pub mod contour_lines;
pub mod contour_raster;
pub mod contour_symbols;
pub mod contours_to_raster_config;
pub mod contours_to_raster_svg;
pub mod course;
pub(crate) mod curve_fit;
pub mod dataset;
pub mod dem;
pub mod dem_from_contours;
pub mod dem_geo_tiff_evaluator;
pub mod differences;
pub mod geometry;
pub mod geotiff;
pub mod gravity_model;
pub mod ground_truth;
pub mod image_template;
pub mod label_set;
pub mod layout;
pub mod line_truth;
pub mod line_vector;
pub mod map;
pub mod map_areas;
pub mod mapillary;
#[cfg(not(target_arch = "wasm32"))]
pub mod mapillary_download;
pub mod mot;
pub mod mot_adapt;
#[cfg(not(target_arch = "wasm32"))]
pub mod mot_archive;
pub mod mot_clip;
pub mod mot_convert;
pub mod mot_cut;
pub mod mot_history;
pub mod mot_land;
pub mod mot_lattice;
pub mod mot_patterns;
pub mod mot_render;
pub mod mot_symbols;
pub mod naming;
#[cfg(feature = "net")]
pub mod net;
pub mod ocd;
pub mod ocd_crs;
pub mod orthophoto;
pub mod orthophoto_services;
pub mod osm;
pub mod osm_classes;
pub mod osm_convert;
pub mod osm_download;
pub mod osm_orienteering;
pub mod osm_style;
pub mod overprint;
pub mod path_builder;
pub mod point_truth;
pub mod point_vector;
pub mod progress;
pub mod qbezier;
pub mod random;
pub mod rectify;
pub mod render;
pub mod renderer;
pub mod report;
pub mod route;
pub mod runnability;
pub mod slope_map;
pub mod snap;
pub mod stats;
pub mod step1_extract;
pub mod step2_obvious_gravity;
pub mod step3_rain_drop;
pub mod step4_elevation;
pub mod step5_elevation_raster;
pub mod step5_gravity_raster;
pub mod svg;
pub mod symbol_kinds;
pub mod terrain;
pub mod terrain_services;
pub mod text;
pub mod tree_vector;
pub mod validate;
pub mod vectorize;
pub mod world_file;
pub mod xml_reader;
pub mod xml_writer;
