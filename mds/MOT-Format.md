# MOT — MaUR-O Tiles (draft, version 1 design)

Status: **draft**. A first slice is implemented: the tile payload codec
(`src/mot.rs`), the ISOM symbol table (`src/mot_symbols.rs`), conversion of a
map to tiles (`src/mot_convert.rs`) and the PMTiles archive (`src/mot_archive.rs`),
with the tools `mauro tiles build` and `mauro tiles query`, the clipping of objects at
tile borders (`src/mot_clip.rs`) and the zoom levels with the per-symbol rules.
A development viewer, `mauro tiles serve`, draws the tiles in a browser through the crate's renderer (`src/mot_render.rs`). Coverage and the levels below the first symbol (zoom 0 to 10, which have only
the coverage) are implemented, and so is the pure part of the history
(`src/mot_history.rs`). Not yet: the history in an archive, other symbol sets,
merging of neighbouring objects. The measurements in [Measurements so far](#measurements-so-far)
come from the throw-away programs in `examples/` (`tile_stats.rs`, `curve_fit.rs`,
`hidden_areas.rs`); the real codec is measured with `mauro tiles build` itself.

MOT is a compact, tiled, vector format for storing *all* orienteering maps of the
world as one map, and for fetching "what is around this location" cheaply. It is
the storage counterpart of the `.omap` format: an `.omap` file is plain XML that
carries the symbol set *and* the objects of a single map; MOT carries only
objects, and shares one symbol set per layer across the whole world.

## Goals

1. **Fast retrieval by location.** A viewer asks for a bounding box (or a tile)
   and gets every object near it without reading anything else.
2. **Small.** Both on disk and over the wire. The target is well below what a
   gzipped `.omap` reaches (see measurements).
3. **One world map.** Not many separate maps: a single map per symbol set, in
   which individual surveys are only *coverage* metadata.
4. **Versioned.** The history of every object is kept, so a viewer can step back
   in time and see who changed what.
5. **Stay a library.** The crate defines the format, the codec and the queries.
   Logins, servers, concurrent writes, permissions and UI belong to o-mnia (see
   [Responsibilities](#responsibilities)).

Non-goals for version 1: editing in place, simplifying geometry (see
[Future adaptations](#future-adaptations)), templates/images, anything that
only matters to Mapper (print settings, part tabs, view state).

## Layers: one world map per symbol set

A **layer** is one world map drawn with one symbol set (ISOM, ISSprOM, ISSkiOM,
ISMTBOM, indoor, ...). A layer has:

- its own symbol set, defined once in the format specification / a versioned
  table (id → kind, colour, draw order, name). Objects store only the symbol id;
- its own tile pyramid;
- its own **coverage** (see below).

The same ground mapped for several disciplines (foot, ski, MTB) is simply the
same place in several layers; they never conflict.

A viewer can:

- show one layer;
- show *all* layers at once by giving them a **priority order** (for example
  ISOM, then ISSprOM, then ISSkiOM...): at every point it draws the highest
  priority layer that covers that point, and masks the layers below it inside
  that coverage. Without masking, a tile with an ISOM map in one corner and an
  ISSkiOM map in the rest would draw both symbol sets on top of each other.

### Coverage

(The stacked view is implemented in `mauro tiles serve`: archives are layers, given in
priority order; each layer's tile is drawn, hides what is below it inside its own
coverage, and is drawn over the rest.)

Each layer stores **coverage polygons** (the area actually surveyed), separate
from the objects. They are needed for two reasons:

1. *masking* in the stacked view (above);
2. telling **mapped but empty** (a stretch of plain forest has no objects) from
   **never mapped**.

Coverage replaces the "map table" idea: there are no separate maps as visible
entities, only footprints with provenance (source, date, licence).

Implemented: a map's footprint is its **land** (`src/mot_land.rs`): where its
symbols are, as wide as they are drawn, every two closer than 10 mm of paper joined
(the triangles of their Delaunay triangulation no side of which is longer), the
areas whole, the holes filled; texts and the 6xx symbols left out, and a piece
smaller than a circle 10 mm wide where the map has a larger one (a scale bar off
the map). Along the line a map was cut by, where its lines and areas end side by
side, its edge is that line. A map with no such land (texts only) has the
rectangle in its own frame round the nodes of the objects it draws instead. It is
stored in every level (simplified to half a pixel below the finest), clipped to
each tile like an area, as an object of the reserved symbol `COVERAGE_SYMBOL`
(65535) with an id of its own, after the objects' (so it is also in the levels
below the first symbol, which have nothing else). The archive's metadata says, for
each coverage id, the file the map was made from (`sources`); a query reports the
maps whose coverage an area is in, which is what tells a place that is mapped but
empty from one that is not mapped. A viewer draws it tinted where no symbol shows
yet, and as an outline over the symbols (not along the edges a tile cut it by).

The white a map leaves blank on its land, its forest as the standard has it, is
stored as areas of the standard's 405 (Forest), as a mapper would draw them: the
land of the symbols' middles less every area with a plain fill and every symbol
showing a colour the forest's white would hide (undergrowth's stripes). The tiles
have no paper: without them a renderer would show whatever is under the map there.
The forest a map draws already covers its land and is left out of it (the land is
of the other symbols): an extract sent back with the forest an import made gets none
more, as it gets none in the seams of its curves (thinner than 1 mm along it).

Not yet: provenance beyond the file name (date, licence).

### Scale

Scale is **not stored in the data**. Geometry is in ground metres; a symbol's
size is paper millimetres × the *display* scale. A layer's symbol set is true
to the ground at one scale, the one its reference map is drawn at (1:10000 for
ISOM, whose 1:15000 maps have symbols two thirds that size on paper and so the
same on the ground; 1:4000 for ISSprOM): drawn at it, a tile looks as the maps
it came from at every zoom, and that is what the renderer's
`TileRenderer::symbol_scale` gives and `mauro tiles serve` uses. Another scale
is possible, but it draws the symbols bigger or smaller than the maps did (a
scale following the zoom keeps them one size on screen, so they shrink against
the ground as one zooms in). The data may carry an optional *suggested display
scale* per coverage polygon, a hint and nothing more.

The converter from `.omap` multiplies paper millimetres by the map's own scale
to get ground coordinates.

## Tiles

- **Web Mercator quadtree**, `z/x/y`, as in slippy maps. Tiles at zoom 13–14 are
  a few km wide, about the size of an orienteering map. (A fixed 1°×1° grid was
  rejected: 1° is ~111 km, a tile would hold dozens of maps and the viewer would
  download far more than it shows.)
- Empty tiles cost nothing: the "islands in the ocean" case is free.
- Objects crossing a tile border are **clipped**, the way vector tiles do it: a
  tile holds the part of an object inside its box *grown by a buffer* (1/32 of
  the tile's side by default, a header parameter of the producer), so a stroke or
  a symbol at the edge is not cut short; a renderer draws each tile clipped to the
  tile itself. A tile is about `(1 + 2 * buffer)^2` times as big as with none,
  which is also what the archive costs (see the measurements).
  - An object entirely inside the grown box is stored **whole**, curves included.
  - One that crosses it is cut, **curves included**: each curve is cut where it
    crosses the box's edge (de Casteljau), the piece inside the same curve, so
    the pieces of neighbouring tiles put back together are the object as drawn
    (a curve split at a tile's edge is one again). A **line** becomes **pieces**, each its own object with the same id; the
    first and last node of a piece that is a cut carry `CLIPPED`. A closed part
    (an area) is cut into a **ring closed along the box's edge**, and the node
    each edge on the border leaves from carries `CLIPPED`, so a renderer fills
    them but does not stroke them.
  - A line whose symbol **lays dashes or symbols out along the whole of it**
    (`dashed`, a dashed border, or a start, mid, end or dash symbol: the
    symbol's `whole` flag) is **not cut**: Mapper spaces the dashes of a section
    to fit its whole length, so a piece cut from it would be spaced differently
    from its neighbour. It is stored whole in every tile it crosses (at the
    finest level; a coarser one thins it anyway). This costs next to nothing:
    the Bologna archive is 0.2% smaller than with an offset-less cut of
    everything, the whole lines being few and mostly short.
  - A **point** or a **text** is not cut: it is in every tile whose grown box
    holds it. `mauro tiles build` stores no texts: a map's texts are its title,
    its credits, its scale, which mean nothing on the one map of the world, and
    a text longer than the buffer would be cut at a tile's edge (below).
  - Limits: a closed ring drawn as a line gets cut edges which a renderer must
    know not to stroke, and a symbol (or text) bigger than the buffer is cut at the
    edge of the neighbouring tile that holds it.
- Inside a tile, objects are **sorted by symbol draw order** and the symbol id is
  run-length coded, so a renderer walks a tile in layer order without sorting.
- Coarser zoom levels hold **generalised** tiles (small objects dropped, lines
  simplified) so the whole world can be shown at once. The finest stored level
  (14 by default) has every object as drawn; a coarser one is built from the
  same objects by the rules of their symbols ([Zoom levels](#zoom-levels)).
  An object has the same id at every level.
- Each tile is compressed as a unit, with **gzip**: a browser decompresses it
  itself (`DecompressionStream`), so a viewer drawing tiles in the browser needs
  no decompressor of its own. On Corno and Borgo Panigale it came out 2.5%
  smaller than the zstd (level 3) the writer used before; zstd -19 or brotli
  would save a little more, at the cost of a decompressor in the viewer.

### Zoom levels

The archive holds a range of levels, `min_zoom` (11 by default) to `max_zoom`
(14). Each level is converted from the map's objects, not derived from the finer
level, so cut pieces and ids stay right. A level coarser than the finest:

- is on a **coarser grid**, about 4096 cells across a tile (each tile says its
  own grid), finer than any pixel it is drawn in;
- leaves out an object whose symbol has not **appeared yet** (`min_zoom` of the
  symbol's rule) or that is **too small to see**: its longer side for an area,
  its length for a line, under `min_size_px` pixels of a 256 pixel tile;
- **flattens the curves** of the rest and **thins their nodes** (Douglas and
  Peucker) by up to `simplify_px` pixels; a node that means something (a dash,
  a gap, the end of a hole, a close point) is kept, and a part left with too
  little to be a line or a ring goes.

The rule belongs to the symbol, in the symbol table: `ZoomRule { min_zoom,
min_size_px, simplify_px }`. The ISOM table's rules are provisional, set by the
family of the code: large water and land cover come first (from zoom 11 or 12),
then roads and railways, index contours, forbidden areas (12), then contours,
cliffs, stony ground, buildings (13), and small features (points, text,
the rest) only at the finest level.

Not yet: merging neighbouring objects of the same symbol (the rule has no field
for it), and levels coarser than 11, which are the coverage footprints.

### Container

One file, clustered by a Hilbert curve, with a directory giving O(1) lookup of
`(layer, z, x, y)` → byte range, so a browser can fetch single tiles with HTTP
range requests from a static host or CDN. This is PMTiles' design; either write
a small container of our own with the same ideas, or reuse PMTiles and keep only
the tile *payload* ours. Tiles are addressed by content hash and the directory is
versioned, so a CDN can cache them forever and a change invalidates only the
tiles it touches.

## Tile payload

### Coordinates

- Integers on a fixed grid (**1 cm**, or **5 cm**; a header parameter, see
  [Decisions](#decisions)), as **deltas** from the previous node, zigzag-coded, varint.
- Relative to the tile's origin, so the first node of an object is a delta from
  the previous object's first node (or the tile origin), not an absolute value.
- Separate streams for flags, dx and dy compress better than one interleaved
  stream.

### Objects

Per object: symbol id (run-length coded in the symbol-sorted order), optional
rotation (rotatable symbols only), geometry, and the extras a symbol kind needs:

| Kind | Geometry | Extras |
| --- | --- | --- |
| Point | one position | rotation |
| Line | path | its width, only where its symbol draws each object at a width of its own (a stairway, a footpath) and this one is not the symbol's |
| Area | path with holes | pattern rotation and origin, only where the symbol has a pattern |
| Text | one or two anchors | text, horizontal/vertical alignment, box size |

A line's **width** is for the symbols a standard gives a minimum width only, which
maps draw as wide as the thing is: ISSprOM's stairway (532), "represented in a
generalized manner", 0.4 mm at least. A map's stairways, at whatever widths it has
them (one of the club's at five), are all one symbol, each stored with the width of
the line its map drew it with, in micrometres as Mapper measures a line, and drawn
that wide, its steps as far into its borders as the symbol has them
(`mot_symbols::at_width`); none where it is the symbol's own, the narrowest. So are
ISSprOM's footpaths, 0.35 mm at least (505: "minimum width 0.35 mm"), one symbol
for each brown and border (501.6 and 501.16 paved, 505 and 505.11 unpaved, in the
brown of light and of heavy traffic), each stored as wide as its map drew it up to
2.5 mm (a footprint of 10 m), its borders at its edges. In the meta byte, bit 4
says it is there, and it follows the object's other extras.

An area's pattern is laid out, when a tile is drawn, on the **world's lattice**
(`mot_lattice`): the UTM grid of the zone, at the symbol set's scale, square to
grid north or turned from it by the **pattern rotation** the tile keeps (only a
turn the mapper gave it), so that areas of one symbol from two maps side by side
continue into each other. The origin is then none.

Where the object's meta byte has bit 5 (with bit 3), or its symbol is the north
lines (601.x), the pattern is **its own**: laid out from the **pattern origin** the
tile keeps, at the rotation it keeps, as its map laid it out (`tiles build
--own-patterns`, for an archive whose areas keep their maps' patterns dot for dot,
or as a mapper moved and turned them). The origin is stored beside the object, not
where the map file has it: Mapper lays patterns out from the paper's origin unless
an object says otherwise, and that can be hundreds of kilometres from the map (a
projected reference point at an easting of 0). `tiles build` moves it by whole
periods of the set's patterns to near each tile, within the object's box, so it
lays out the same lines and dots; drawn from that far, the slightest difference of
scale between two tiles (each is drawn at its own latitude's) would move every dot.
The periods are the set's on the map's paper: a map at another scale than the
set's (1:15000 in ISOM's 1:10000) has them shorter or longer there.

What is drawn is the set's pattern, from the map's origin. Where the map's own is
the set's turned or moved, `tiles build` stores the origin and rotation that lay
the set's out as the map's (`mot_patterns::PatternFit`); where nothing does, an
area of randomly placed triangles or dots is stored as the set's single triangle
or dot for each element its map draws, not as an area (see the README).
The rotation is then the map's turn on the earth plus, for a pattern Mapper turns
with the object, the object's own: a renderer lays the pattern out from the origin
at that rotation, since square to a tile's paper (as Mapper draws a pattern that
does not turn) would be square to the tile, and start again at each one's corner.

### Paths

A path is a command stream, like MVT's, extended with cubic curves:

- `MoveTo`, `LineTo(n)`, `CurveTo(n)`, `Close`;
- a run of `LineTo` is stored as bare deltas;
- a cubic is two control-point deltas plus an end-point delta (control points
  stay near their node, so the deltas are small);
- Mapper's per-node flags are kept: dash point, gap, hole start, close;
- a flag marks an edge **created by clipping at a tile border**, so a renderer
  does not draw an area's outline along the tile edge;
- a line whose dashes or symbols depend on its whole length is stored whole (see
  Tiles), not cut, so its dashes meet the neighbouring tile's.

Curves are coded losslessly in version 1. Coarse zoom levels flatten them.

### Coordinate frame

Coordinates are stored in **Web Mercator** grid units, relative to
the tile origin. Ground resolution is then at least as fine as the grid size at every
latitude, at a small cost in bits at high latitudes. The converter has to
reproject: projected = paper × map scale × the grid and auxiliary scale factors,
rotated by the grivation, from the projected reference point (Mapper's own
transform), then from the map's CRS to Mercator. This holds however far the map
is from its reference point: a file whose UTM reference point slipped to an
easting of 0 has its objects drawn 600 km from it, and they are still where
Mapper shows them. A map in a CRS the converter cannot project is laid out from
its geographic reference point on the ellipsoid instead, good to a few meters in
ten kilometers. Maps without a georeference cannot be placed and are rejected.

## History

Every object has a **stable id** (the same in every tile it was clipped into) and
a **version**. A version is valid from one changeset to another; the current
version has an open end. Modification is append-only: moving a contour closes the
old version and creates a new one; undoing a change is a new, inverse changeset.
This is the model of OpenStreetMap's full-history data.

Each tile has two parts:

- **head**: only the current objects. This is what a viewer loads by default, and
  it is as small as a tile without history;
- **history** (sidecar): closed versions. Loaded only when the user uses the
  timeline.

The map at time *T* is head ∪ history, filtered on `from ≤ T < to`.

**Changesets** are a separate table: id, timestamp, author id, comment, tool.
Objects hold only the changeset id (one varint). The author id is opaque to the
format: identities and logins are o-mnia's. Optional periodic snapshots (yearly)
speed up time travel on long histories. The timeline of a viewer comes from the
changeset table (for example a histogram of changes in the visible area, with
author and comment).

Implemented (`src/mot_history.rs`, the pure part): a `ChangeLog` of `Changeset`s
(id, time, author, comment, tool; encoded as bytes, with `at_time` to find the
changeset which says what the map was at a moment); `VersionedTile`, a tile's
versions, with `apply` (a changeset's `Add`, `Remove` and `Replace`, all or
nothing, each later than the last), `at` (the tile as it was after a changeset),
`head`, `revert` (the changes which put the tile back as before a changeset,
to be made as one of their own, so both stay in the history; an object a later
changeset changed again is left as that one left it) and `changes_to` (the changes
which make the head a tile given whole, object by object: an application that
works out the tile as it is to be, by cutting and adding, gets the changeset from
it). `mot_archive::write_payloads` writes an archive from heads kept as payloads. The head is
encoded as an ordinary tile payload, so a viewer which knows nothing of history
reads it unchanged; the history sidecar holds the closed versions and when each
current object was born (nothing, for one as first stored: a map with no changes
has a sidecar of a few bytes). Not yet: putting the sidecar in an archive (the
open question below), snapshots, and anything of authors or logins, which are
o-mnia's.

## Responsibilities

Source of truth: the **changeset log plus the store of whole, unclipped
objects**. Tiles are a **derived artefact**, rebuilt for just the tiles a
changeset touches.

| In this crate (MaUR-O) | In o-mnia |
| --- | --- |
| The tile format (head and history) | Login and identities |
| Encode/decode: objects ↔ tiles, `Map` ↔ tiles | The server or database holding the log and the tiles |
| "Apply a changeset to a tile", "read this tile at time *T*" | Concurrent edits, permissions, moderation, revert |
| Bounding-box query | The UI: timeline, layer picker |
| CLI tools: `mauro tiles build`, `mauro tiles query` | Calling the crate to rebuild tiles after a change |
| Rendering from decoded tiles (also in wasm) | |

If the crate also had to ship a store with its own writes (a file or SQLite), that
would be a much bigger project and would break the library-plus-CLI rule in
`CLAUDE.md`.

## Measurements so far

Taken with the programs in `examples/`, on a 1:4000 city map (Bologna /
Casalecchio, 75 MB `.omap`) and a 1:15000 forest map (Corno alle Scale, 23 MB).
"Raw" is the proposed delta/varint stream, one interleaved stream, objects sorted
by symbol, first node of each object absolute, one flag byte per node, 1 cm grid.

| | Bologna | Corno |
| --- | --- | --- |
| Objects / nodes | 271,051 / 2.68 M | 57,362 / 669 k |
| Curve starts | 7.7% of nodes | 13.4% of nodes |
| `.omap` | 74.7 MB | 22.7 MB |
| `.omap` + gzip -9 | 17.5 MB | 4.4 MB |
| MOT estimate, raw | 14.0 MB | 3.4 MB |
| MOT estimate, zstd -19 | 9.7 MB | 2.4 MB |
| MOT, 5 cm grid, zstd -19 | 8.3 MB | — |
| MOT, 10 cm grid, zstd -19 | 7.4 MB | — |

About 9× smaller than the XML and about 1.8× smaller than its gzip. The estimate
leaves out tile-local origins and separate streams (expected to save another 10–20%).
The bigger win is **per-tile access**: reading one neighbourhood without
decompressing the whole map.

### Measurements of the codec

`mauro tiles build` on the same two maps, 5 cm grid, zoom 14, each tile
compressed on its own with zstd -19 (the archives are gzip now; these sizes
were taken before). Objects of hidden symbols and drawing aids are
left out (in Corno they are 44,000 of 57,000 objects, the reason it is so much
smaller than the estimate above); symbols not in the ISOM table are remapped or
dropped (Bologna is an ISSprOM map, so most of its objects are stored under
another symbol, which can be wrong).

| | Bologna (ISSprOM, 1:4000) | Corno (ISOM, 1:15000) |
| --- | --- | --- |
| Objects stored | 254,663 (15,810 dropped) | 13,333 (83 dropped) |
| Tiles | 78 | 12 |
| Raw payload | 14.7 MB | 1.6 MB |
| Per-tile zstd -19 | 9.1 MB | 1.05 MB |
| `.omap` | 74.7 MB | 22.7 MB |

Querying a 300 m square in the archive of both maps reads two tiles and takes a few
milliseconds.

What clipping costs: the size of the Bologna archive (PMTiles, zstd per tile) by
buffer, as a fraction of the tile's side.

| Buffer | Archive | Tiles |
| --- | --- | --- |
| 0 | 8.6 MB | 64 |
| 1/64 | 9.2 MB | 65 |
| 1/32 (default) | 9.8 MB | 67 |
| 1/16 | 10.9 MB | 67 |

With no buffer it is smaller than storing every object whole in each tile it
touches (about 9.1 MB), but a stroke or symbol at a border is then cut short.

Zoom levels, the Bologna archive (PMTiles, zstd per tile, 5 cm grid at the finest
level), by the coarsest level kept:

| Levels | Archive | Objects at the level added | Tiles at the level added |
| --- | --- | --- | --- |
| 14 only | 9.75 MB | 254,663 | 67 |
| 13 to 14 | 10.57 MB (+0.82) | 35,813 | 22 |
| 12 to 14 | 10.83 MB (+0.25) | 11,197 | 10 |
| 11 to 14 | 10.83 MB (+0.001) | 69 | 2 |

The coarse levels cost 11% of the archive, and a 3 km square read at zoom 12
takes 2 tiles and 1,400 objects where zoom 14 takes 6 and 22,400.

## Future adaptations

These were measured or discussed and deliberately left out of version 1. The
format should not prevent any of them.

### Curve fitting

Replacing runs of near-collinear straight segments by cubic beziers. Tolerance
has to be in *paper* units (hand-digitised points are noisy, so 3 cm on the
ground fits almost nothing). With 0.03–0.05 mm of paper: Corno saves 6–9% after
zstd, Bologna saves nothing (control points cost more entropy than the nodes
they replace). Revisit if a better fit (with protected corners and dash points,
and shared-border awareness) shows a clear gain.

Done only where the map's objects are cut (`src/mot_cut.rs`, `src/curve_fit.rs`): the
edges a cut makes, round a line grown to its drawn width or along an outline grown so that
it shows, come out of the boolean operations as hundreds of points, some in the same place.
They are thinned, and fitted with beziers where that takes fewer coordinates, within
0.005 mm; the map's own edges and curves are kept as they are. On Comacchio, the dehors
(714) went from 756 nodes to 497, the largest from 165 to 39.

### Removing hidden overlap between areas

Only opaque solid fills hide what is under them. Measured: 4–7% of the fill
area is hidden, only 3 (Corno) and 562 (Bologna) objects are hidden entirely
(0.2% of the nodes), and the rest are partly hidden, where clipping adds nodes
along the cuts. Little to gain. If done, do it **only when building display
tiles**, never on the source objects: deleting the road above a meadow must make
the meadow reappear.

### Faces with shared borders (planar subdivision)

Instead of independent area objects, a plane of **faces** whose borders are
stored once and referenced by the faces on both sides (the TopoJSON idea). Empty
space is a face too. Measured: half of the area-border length is shared, so
area borders shrink to about 75% — about 2% of the total on Corno, 7% on
Bologna. Benefits beyond size: no gaps or slivers between neighbours, no draw-order
problems between solid areas, point-in-face queries.

Things the model would have to handle: a face carries a *set* of visible symbols,
not one (patterns over fills, with per-object pattern origin and rotation);
lines that run along a border (an edge may carry a line symbol); curves, which
must be flattened to compute the overlay; and editing and history, since moving
a shared border changes two areas and deleting an area loses what was under it.

It fits as a **derived display format built when tiles are built**. Version 1
reserves an object kind "face" and an "arc table" in the tile layout (empty in
version 1) so it can be added without breaking existing files. The 1 cm
integer grid makes the planar overlay exact (no floating-point robustness
issues).

### Other

- A better container (a purpose-built one instead of PMTiles, or PMTiles itself).
- Level-of-detail rules per symbol (which symbols survive which zoom).
- A "suggested display scale" per coverage polygon.
- Raster tiles as a fallback for viewers without a vector renderer.

## Decisions

Settled in discussion (recorded here so the codec can rely on them):

1. **Coordinate frame: Web Mercator**, relative to the tile origin. The grid is a
   **header parameter**: 1 cm is fine, and **5 cm is acceptable** (it saves ~15%;
   Mercator units are larger than ground units away from the equator, so the
   ground grid is finer than the nominal one).
2. **Symbol sets: ISOM (2017-2) first, then ISSprOM (2019)**, both implemented as
   tables (`SymbolTable`). A map is stored in the table of the standard it is
   drawn to, found from what it says or from which table's symbols it uses; one
   archive holds one symbol set (one layer), so there is an archive per layer.
3. **Per-symbol zoom rules** (implemented as `ZoomRule`, see [Zoom levels](#zoom-levels)). The symbol table of a layer carries, for each
   symbol, the rules that generalise it for coarse zoom levels, for example:
   the lowest zoom it appears at, a minimum size below which an object is
   dropped, a simplification tolerance, and whether neighbouring objects of the
   symbol may be merged. The world view depends on these rules, so they are
   part of the symbol table and not of the converter.
4. **Objects with no symbol in the global set** are mapped to the **closest
   symbol** and the converter emits a warning for each such mapping. If there
   is none, the object is dropped, also with a warning. "Closest" means: the
   same symbol code first (the ISOM number), then the same kind (point, line or
   area) with the nearest colour, size and name; the choice is deterministic and
   the warning names both symbols. If nothing is close enough it is dropped.

5. **Container: PMTiles v3, through the Rust `pmtiles` crate** (`default-features
   = false` plus `write`, in the CLI tools only, so the library and its wasm
   build stay free of tokio and the HTTP backends). Whether the crate can also
   serve the wasm reader is still to be checked; if not, the reader implements
   the small v3 directory format itself. PMTiles holds one tileset per file, so a
   layer (and the history sidecar) is either its own archive or a layer inside
   each tile's payload — see the open questions.
6. **Zoom range.** The viewer shows anything from the whole world on one screen
   down to about 10 m across the screen. In slippy-map terms that is zoom 0–2
   at the top and about zoom 24 at the bottom (about 1 cm per pixel on a
   ~1000 px screen). *Stored* levels and *displayed* levels are different
   things: vector tiles are stored only down to about zoom 14 (a tile about 2.4
   km wide at the equator), and the viewer *overzooms* them, since vectors scale.
   At the top, symbols have a per-symbol `min_zoom` (see decision 3), so the
   coarse levels (about zoom 0–10) hold essentially only the **coverage
   footprints**, which is cheap; objects appear from about zoom 11–12.
   The 5 cm grid matters only at the deepest zoom (5 cm is about 5 px at 10 m
   per screen): check on real maps that a polyline and a curve still look smooth
   there, otherwise use 1 cm.

7. **Symbol-set versioning: one layer per standard, with a versioned symbol
   table.** Symbol ids are assigned once and never renumbered; each symbol also
   keeps its standard code (101, 302.1, ...) for crosswalks. A new edition of a
   standard only adds or deprecates symbols. Maps drawn in an older edition are
   converted on import with the closest-symbol rule (decision 4), and the layer
   metadata records the edition each map was drawn in. Stored objects and their
   history therefore stay valid as the table grows. After ISOM the order is
   ISSprOM 2019 (its symbol set is already in the repo), then ISSkiOM and
   ISMTBOM; indoor has no ISO standard and needs its own table; the OSM-carto
   set comes last, being no orienteering standard.

## Open questions

1. How a layer and the history sidecar map onto PMTiles (one archive each, or layers inside the tile payload).
