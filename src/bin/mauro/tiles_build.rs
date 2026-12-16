//! Converts maps into a MOT archive: the tiled world-map format of
//! `mds/MOT-Format.md`, in a PMTiles file.
//!
//! ```text
//! mauro tiles build [--standard auto|isom|issprom] [--zoom 14] [--min-zoom 0] [--grid-cm 5]
//!               [--buffer 0.03125] [--own-patterns] --output world.pmtiles <map-file>...
//! ```
//!
//! The maps are Mapper files or OCAD files (converted as `mauro render` converts
//! them). Each map must be georeferenced with a geographic reference point (Mapper's
//! `<ref_point_deg>`, which every georeferenced map it saves has; an OCAD file in a
//! UTM zone is placed from its reference point) so it can be
//! placed on the earth; one that is not is skipped with a warning. All the
//! maps go into one archive, their objects merged tile by tile.
//!
//! The symbols are those of a table: ISOM 2017-2 or ISSprOM 2019-2, found for each
//! map from what it says it is drawn to and from the symbols its objects use
//! (`--standard auto`), or the one asked for. One archive holds one symbol set:
//! maps of both give two archives, written as `FILE` with `.isom` and `.issprom`
//! before its extension. A symbol of the map that is not in the table is stored
//! as the closest one (same code, the symbol it is a variant of,
//! or the same name) or, where there is none, its objects are dropped; either
//! is reported as a warning, with how many objects it concerns. Maps whose codes
//! are their own (a club's set, an older edition) are matched first by a
//! cross-reference table, `--symbol-map` (see `SymbolMap`). Objects of
//! hidden symbols and drawing aids are left out: they draw nothing.
//!
//! | option | default | |
//! |---|---|---|
//! | `--zoom` | 14 | the finest zoom level, 1 to 20 (14 is about 2 km wide): every object is kept as drawn |
//! | `--min-zoom` | 0 | the coarsest zoom level |
//! | `--grid-cm` | 5 | resolution of the nodes, in centimetres of Mercator |
//! | `--buffer` | 0.03125 | how far past its edge a tile keeps what it holds, as a fraction of its side |
//! | `--symbol-map` | none | a cross-reference table from the maps' own codes to the standard's |
//! | `--report` | none | a JSON file saying, for each warning about a symbol, what its objects became and where some of them are |
//! | `--choices` | none | for some of the maps, which symbol of the standard some of their symbols are drawn as |
//! | `--own-patterns` | off | each area's pattern where its map lays it out, not on the world's lattice |
//!
//! The levels from `--zoom` up to `--min-zoom` are all written. The finest has
//! every object as drawn. A coarser level has only what the rules of each symbol
//! (its `min_zoom`, a size under which an object is too small to see, how far
//! its line may be moved to have fewer nodes) keep at that zoom, on a coarser
//! grid, so a zoomed-out view reads a little of the archive instead of all of
//! it. The objects have the same ids at every level.
//!
//! Where a map's symbol is not drawn like the standard's it is stored as, its
//! objects are adapted to it (`maur_o::mot_adapt`): cut where the colour orders
//! disagree, reversed where the symbols draw on opposite sides of the line (and
//! moved aside where they stand at another distance from a line not drawn),
//! stored as an area where the map's symbol paints a middle with no outline
//! and the standard's outlines it, made the smallest square of an area where
//! the standard has a point's symbol (a single dot of stony ground) as an area
//! only, and
//! filled under where the map's symbol paints a middle the standard's leaves
//! empty. Each is a warning, one per symbol: a symbol stored as another and
//! filled under is one warning saying both.
//!
//! `--report FILE` writes the warnings about symbols as JSON too, for a page to
//! show them: for each map (`path` as given, `standard`), its `notes`, each with
//! the warning's `text`, the map's `symbol` (its index among the map's symbols,
//! its `code` and `name`), what its objects `became` (the table's `id`, `code`
//! and `name` of each; none where they were left out), `how` the symbol was
//! matched (`parent`, `name`, `table`, `chosen`, or null for objects adapted or
//! left out),
//! the symbol map's `line`, how many `objects`, and up to 200 `samples` of where
//! they are (`at`, `[longitude, latitude]`, and `bounds`, `[west, south, east,
//! north]`, in degrees), spread over the map in an order along which one is
//! usually close to the next.
//!
//! `--choices FILE` says, map by map, what some of their symbols are drawn as,
//! before the symbol map or their codes: a section, the path of a map in
//! brackets as given on the command line, then a line per symbol, its index
//! among the map's symbols, the standard's code it is drawn as (`-` to leave it
//! out), and its own code, which must be the symbol's at that index:
//!
//! ```text
//! [maps/Corno.omap]
//! 41 104 106.0
//! 57 - 602
//! ```
//!
//! A choice not taken (no such symbol, a code the standard has not) is a
//! warning. Its objects are reported as matched `chosen`.
//!
//! Every level also has the area each map covers (a rectangle in the map's own
//! frame round the objects it draws), as an area of its own in the tiles, so the
//! levels too coarse for any symbol (below zoom 11 for ISOM) still say where
//! there is a map. The archive remembers which file each came from.
//!
//! A tile holds the part of each object inside its box grown by the buffer, so
//! a line or a symbol at the edge is not cut short; an object that crosses the
//! box has its curves flattened and is cut: a line into pieces that say where
//! they were cut, an area into a ring closed along the edge. A line whose symbol
//! spaces dashes or symbols along its whole length is not cut but kept whole in
//! every tile it crosses, as Mapper's spacing depends on that length.
//!
//! Exit codes: 0 success, 1 bad usage, 2 a map cannot be read or none can be
//! converted, 4 the archive (or the report) cannot be written.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use maur_o::mot::{Tile, TileId};
use maur_o::mot_archive::{write, ArchiveInfo};
use maur_o::mot_convert::{
    convert_levels, merge_tiles, read_placed_map, symbol_samples, Options, SymbolNote,
};
use maur_o::mot_symbols::{Choice, Match, SymbolMap, SymbolTable};
use maur_o::osm_orienteering::Standard;

/// Which symbol set the maps are stored in.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum StandardArg {
    /// Each map in the standard it is drawn to.
    Auto,
    /// Every map in ISOM 2017-2.
    Isom,
    /// Every map in ISSprOM 2019-2.
    Issprom,
}

#[derive(Parser)]
#[command(about = "Converts Mapper or OCAD maps into a MOT archive (tiled world map, in PMTiles).")]
pub struct Args {
    /// The maps to convert (.omap or .xmap).
    #[arg(value_name = "MAP_FILE", required = true)]
    maps: Vec<PathBuf>,

    /// The archive to write.
    #[arg(short, long, value_name = "FILE")]
    output: PathBuf,

    /// The symbol set to store the maps in: each in its own standard, found from
    /// what it says and what its symbols are (`auto`), or all in one. One
    /// archive holds one symbol set: with several, the archives are written as
    /// FILE with `.isom` or `.issprom` before its extension.
    #[arg(long, value_enum, default_value = "auto")]
    standard: StandardArg,

    /// The finest zoom level, where every object is kept as drawn.
    #[arg(long, default_value_t = 14, value_parser = clap::value_parser!(u8).range(1..=20))]
    zoom: u8,

    /// The coarsest zoom level. The levels between are generalised by the
    /// symbols' own rules, and those too coarse for any symbol to appear at have
    /// only the area each map covers.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=20), value_name = "ZOOM")]
    min_zoom: u8,

    /// How far past its edge a tile keeps what it holds, as a fraction of the
    /// tile's side (0 to 0.5).
    #[arg(long, default_value_t = 0.03125, value_parser = parse_buffer, value_name = "FRACTION")]
    buffer: f64,

    /// Keep each area's fill pattern where its map lays it out (from the
    /// object's pattern origin, turned as Mapper draws it), dot for dot, not on
    /// the world's lattice: areas of one symbol from two maps side by side then
    /// no longer continue into each other.
    #[arg(long)]
    own_patterns: bool,

    /// Resolution of the nodes, in centimetres of Mercator.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..=100), value_name = "CM")]
    grid_cm: u32,

    /// A cross-reference table saying which symbol of the standard each symbol
    /// of the maps is, for maps whose codes are their own: a `[standard]`
    /// section, then lines of a code (and a name in quotes, for the symbols of
    /// that code it starts), the codes it may become (the one of the same kind
    /// and closest in line width is taken; of those drawn at any width, the
    /// footpaths, the one whose borders are dashed as the map's and whose brown
    /// is closest), or `-` to leave it out. It comes
    /// before matching by code, for every map not drawn to the standard itself.
    #[arg(long, value_name = "FILE")]
    symbol_map: Option<PathBuf>,

    /// A JSON file to write the warnings about symbols to: for each, what the
    /// symbol's objects became, how it was matched, and where up to 200 of
    /// them are.
    #[arg(long, value_name = "FILE")]
    report: Option<PathBuf>,

    /// What some symbols of some of the maps are drawn as, chosen for each map:
    /// a `[path]` section per map, as given here, then lines of a symbol's
    /// index, the standard's code it is drawn as (or `-` to leave it out), and
    /// its own code.
    #[arg(long, value_name = "FILE")]
    choices: Option<PathBuf>,
}

/// The text of a `--choices` file: the choices of each map, by its path as given.
fn parse_choices(text: &str) -> Result<BTreeMap<String, Vec<Choice>>, String> {
    let mut out: BTreeMap<String, Vec<Choice>> = BTreeMap::new();
    let mut map: Option<String> = None;
    for (i, raw) in text.lines().enumerate() {
        let err = |what: &str| format!("line {}: {what}", i + 1);
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(path) = line.strip_prefix('[') {
            let path = path
                .strip_suffix(']')
                .ok_or_else(|| err("a section is a map's path in brackets"))?;
            out.entry(path.to_string()).or_default();
            map = Some(path.to_string());
            continue;
        }
        let map = map
            .as_ref()
            .ok_or_else(|| err("a choice before any [map] section"))?;
        let mut parts = line.splitn(3, char::is_whitespace);
        let (Some(index), Some(to), Some(code)) = (parts.next(), parts.next(), parts.next()) else {
            return Err(err(
                "a choice is a symbol's index, what it becomes (or -), and its code",
            ));
        };
        let index = index
            .parse()
            .map_err(|_| err(&format!("{index:?} is not a symbol's index")))?;
        out.get_mut(map).expect("its section").push(Choice {
            index,
            code: code.trim().to_string(),
            to: (to != "-").then(|| to.to_string()),
        });
    }
    Ok(out)
}

/// How many objects of a symbol `--report` says where they are.
const REPORT_SAMPLES: usize = 200;

/// `text` as a JSON string, with its quotes.
fn json_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A number of degrees in JSON: to a centimetre or so, and never NaN.
fn json_degrees(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.7}")
    } else {
        "0".into()
    }
}

/// One map's notes as `--report` writes them.
fn report_map(
    path: &Path,
    table: &SymbolTable,
    map: &maur_o::map::Map,
    anchor: &maur_o::orthophoto::GeographicAnchor,
    notes: &[SymbolNote],
) -> String {
    let entry = |id: &u16| {
        table.get(*id).map_or_else(String::new, |e| {
            format!(
                "{{\"id\":{id},\"code\":{},\"name\":{}}}",
                json_string(&e.code),
                json_string(&e.name)
            )
        })
    };
    let notes: Vec<String> = notes
        .iter()
        .map(|n| {
            let symbol = &map.symbols[n.symbol];
            let became: Vec<String> = n.became.iter().map(entry).filter(|e| !e.is_empty()).collect();
            let how = match n.how {
                Some(Match::Code) => "\"code\"",
                Some(Match::Parent) => "\"parent\"",
                Some(Match::Name) => "\"name\"",
                Some(Match::Table) => "\"table\"",
                Some(Match::Chosen) => "\"chosen\"",
                None => "null",
            };
            let samples: Vec<String> = symbol_samples(map, anchor, n.symbol, REPORT_SAMPLES)
                .unwrap_or_default()
                .iter()
                .map(|s| {
                    format!(
                        "{{\"at\":[{},{}],\"bounds\":[{}]}}",
                        json_degrees(s.at.0),
                        json_degrees(s.at.1),
                        s.bounds.map(json_degrees).join(",")
                    )
                })
                .collect();
            format!(
                "{{\"text\":{},\"symbol\":{{\"index\":{},\"code\":{},\"name\":{}}},\"became\":[{}],\"how\":{how},\"line\":{},\"objects\":{},\"samples\":[{}]}}",
                json_string(&n.text),
                n.symbol,
                json_string(symbol.code()),
                json_string(symbol.name()),
                became.join(","),
                n.line.map_or("null".into(), |l| l.to_string()),
                n.objects,
                samples.join(",")
            )
        })
        .collect();
    format!(
        "{{\"path\":{},\"standard\":{},\"notes\":[{}]}}",
        json_string(&path.display().to_string()),
        json_string(table.standard),
        notes.join(",")
    )
}

fn parse_buffer(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(v) if (0.0..=0.5).contains(&v) => Ok(v),
        _ => Err(format!("not a fraction between 0 and 0.5: {text:?}")),
    }
}

fn run(args: Args) -> Result<(), (ExitCode, String)> {
    if args.min_zoom > args.zoom {
        return Err((
            ExitCode::from(1),
            "Error: --min-zoom is finer than --zoom".into(),
        ));
    }
    let symbol_map = match &args.symbol_map {
        None => SymbolMap::default(),
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|e| {
                (
                    ExitCode::from(1),
                    format!("Error: cannot read {}: {e}", path.display()),
                )
            })?;
            SymbolMap::parse(&text)
                .map_err(|e| (ExitCode::from(1), format!("Error: {}: {e}", path.display())))?
        }
    };
    let choices = match &args.choices {
        None => BTreeMap::new(),
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|e| {
                (
                    ExitCode::from(1),
                    format!("Error: cannot read {}: {e}", path.display()),
                )
            })?;
            parse_choices(&text)
                .map_err(|e| (ExitCode::from(1), format!("Error: {}: {e}", path.display())))?
        }
    };
    // Every line of the table must name symbols its standard has, whether or
    // not a map is stored in it.
    for standard in [Standard::Isom, Standard::Issprom] {
        SymbolTable::new(standard)
            .with_symbol_map(&symbol_map)
            .map_err(|e| (ExitCode::from(1), format!("Error: symbol map: {e}")))?;
    }
    let options = Options {
        zoom: args.zoom,
        detail_zoom: args.zoom,
        grid_cm: args.grid_cm,
        buffer: args.buffer,
        land: true,
        own_patterns: args.own_patterns,
    };
    // One archive per symbol set: what is to go in it so far.
    struct Group {
        standard: Standard,
        tiles: BTreeMap<TileId, Tile>,
        next_id: u64,
        sources: Vec<(u64, String)>,
    }
    let mut groups: Vec<Group> = Vec::new();
    let mut converted_maps = 0usize;
    let mut reported: Vec<String> = Vec::new();
    for path in &args.maps {
        let bytes = std::fs::read(path).map_err(|e| {
            (
                ExitCode::from(2),
                format!("Error: cannot read {}: {e}", path.display()),
            )
        })?;
        let (map, anchor) = read_placed_map(&bytes)
            .map_err(|e| (ExitCode::from(2), format!("Error: {}: {e}", path.display())))?;
        let Some(anchor) = anchor else {
            eprintln!(
                "Warning: {} has no geographic reference point; skipped",
                path.display()
            );
            continue;
        };
        let standard = match args.standard {
            StandardArg::Isom => Standard::Isom,
            StandardArg::Issprom => Standard::Issprom,
            StandardArg::Auto => SymbolTable::detect(&map),
        };
        let (table, not_taken) = SymbolTable::new(standard)
            .with_symbol_map(&symbol_map)
            .expect("checked above")
            .with_choices(
                &map,
                choices
                    .get(&path.display().to_string())
                    .map_or(&[][..], Vec::as_slice),
            );
        for warning in &not_taken {
            eprintln!("Warning: {}: {warning}", path.display());
        }
        let index = match groups.iter().position(|g| g.standard == standard) {
            Some(i) => i,
            None => {
                groups.push(Group {
                    standard,
                    tiles: BTreeMap::new(),
                    next_id: 0,
                    sources: Vec::new(),
                });
                groups.len() - 1
            }
        };
        let converted = match convert_levels(
            &map,
            &anchor,
            &table,
            groups[index].next_id,
            args.min_zoom,
            &options,
        ) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Warning: {}: {e}; skipped", path.display());
                continue;
            }
        };
        for warning in &converted.warnings {
            eprintln!("Warning: {}: {warning}", path.display());
        }
        if args.report.is_some() {
            reported.push(report_map(path, &table, &map, &anchor, &converted.notes));
        }
        eprintln!(
            "{} ({}): {} objects stored ({} dropped, {} under another symbol, {} hidden or helper left out)",
            path.display(),
            table.standard,
            converted.objects,
            converted.dropped,
            converted.remapped,
            converted.hidden
        );
        for level in &converted.levels {
            eprintln!(
                "  zoom {}: {} objects ({} left out by the symbols' rules), {} tiles",
                level.zoom, level.objects, level.generalized, level.tiles
            );
        }
        groups[index].next_id = converted.next_id;
        if let Some(id) = converted.coverage_id {
            let name = path.file_name().map_or_else(
                || path.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            );
            groups[index].sources.push((id, name));
        }
        merge_tiles(&mut groups[index].tiles, converted.tiles);
        converted_maps += 1;
    }
    if let Some(report) = &args.report {
        std::fs::write(report, format!("{{\"maps\":[{}]}}\n", reported.join(","))).map_err(
            |e| {
                (
                    ExitCode::from(4),
                    format!("Error: cannot write {}: {e}", report.display()),
                )
            },
        )?;
    }
    if converted_maps == 0 {
        return Err((
            ExitCode::from(2),
            "Error: none of the maps could be converted".into(),
        ));
    }
    let several = groups.len() > 1;
    for group in &groups {
        let info = ArchiveInfo {
            layer: group.standard.name().to_string(),
            grid_cm: args.grid_cm,
            min_zoom: args.min_zoom,
            max_zoom: args.zoom,
            sources: group.sources.clone(),
        };
        let path = if several {
            suffixed(&args.output, &group.standard)
        } else {
            args.output.clone()
        };
        write(&path, &group.tiles, &info)
            .map_err(|e| (ExitCode::from(4), format!("Error: {e}")))?;
        eprintln!("{} tiles written to {}", group.tiles.len(), path.display());
    }
    Ok(())
}

/// `world.pmtiles` as `world.isom.pmtiles`.
fn suffixed(path: &Path, standard: &Standard) -> PathBuf {
    let tag = match standard {
        Standard::Isom => "isom",
        Standard::Issprom => "issprom",
    };
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let name = match path.extension().and_then(|e| e.to_str()) {
        Some(ext) => format!("{stem}.{tag}.{ext}"),
        None => format!("{stem}.{tag}"),
    };
    path.with_file_name(name)
}

/// What an exit code of this subcommand means, as the module's own
/// documentation lists them.
pub fn exit_meaning(code: i32) -> Option<&'static str> {
    Some(match code {
        0 => "success",
        1 => "usage error",
        2 => "a map could not be read, or none could be converted",
        4 => "the archive (or the report) could not be written",
        _ => return None,
    })
}

/// Runs `mauro tiles build`.
pub fn main(args: Args) -> ExitCode {
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, message)) => {
            if !message.is_empty() {
                eprintln!("{message}");
            }
            code
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choices_are_read_map_by_map() {
        let text = "# chosen\n[maps/Corno del Bosco.omap]\n41 104 106.0\n57 - 602 x\n\n[b.omap]\n";
        let c = parse_choices(text).unwrap();
        assert_eq!(
            c["maps/Corno del Bosco.omap"],
            vec![
                Choice {
                    index: 41,
                    code: "106.0".into(),
                    to: Some("104".into())
                },
                Choice {
                    index: 57,
                    code: "602 x".into(),
                    to: None
                },
            ]
        );
        assert!(c["b.omap"].is_empty());
        assert!(parse_choices("41 104 106.0")
            .unwrap_err()
            .contains("before any"));
        assert!(parse_choices("[a]\n41 104").unwrap_err().contains("line 2"));
        assert!(parse_choices("[a]\nx 104 106").is_err());
    }
}
