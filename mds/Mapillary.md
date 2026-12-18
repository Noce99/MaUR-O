# Street-level photos of a map's ground (`mauro street`, from Mapillary)

A new subcommand, `mauro street`, downloads every Mapillary photo of a map's ground (or of an
area given by `--bbox`/`--around`) with when it was taken, where, and which way the camera
looked. The point is a **dataset for the networks**: each photo has a position and a heading, and
the map under it is already vector, so pairs (ground-level photo → symbols) come without labelling
anything by hand. Downloading is the first piece; the labels from the map are a later one. Planned and
implemented on 2026-12-18.

## Status

| Piece | Where | State |
|---|---|---|
| Area → query boxes, splitting, URLs, JSON, filters, thinning | `src/mapillary.rs` | done |
| The token: environment, then a git-ignored file | `src/bin/mauro/secrets.rs`, `.gitignore` | done |
| The download (HTTP, retries, resume, a folder each), in the library for other programs too | `src/mapillary_download.rs` | done |
| The subcommand: options, area, filters, progress bars, output folder, exit codes | `src/bin/mauro/street.rs` | done |
| Flags, defaults, exit codes | `config/defaults.toml`, `tests/data/defaults.toml` | done |
| TUI screen, a secret (masked) field kind | `tui/screens/street.rs`, `tui/form.rs`, `tui/home.rs` | done |
| Tests: unit (offline fixture), integration (offline exit paths) | `src/mapillary.rs`, `tests/street.rs`, `tests/data/mapillary_images.json` | done |
| Docs | module doc comment, `README.md`, `CLAUDE.md`, `lib.rs`, `mds/ImplementationDetails.md` | done |
| **Later:** labels from the map (`mauro net street dataset`) | — | phase 2 |
| **Later:** the photos into the map, a rotated point symbol each | — | phase 2 |
| Every picture rectified: panoramas into level views round the compass, photos levelled and undistorted (`--views`, `--fov`, `--pitch`, `--keep-original`) | `src/rectify.rs`, `src/mapillary_download.rs` | done |
| **Later:** coverage vector tiles, for large areas | — | phase 2 |

## What the API gives (v4, read 2026-12-18)

From <https://www.mapillary.com/developer/api-documentation>:

- **Token**: a client token from <https://mapillary.com/dashboard/developers>, sent as the header
  `Authorization: OAuth <token>` (the docs discourage `?access_token=` for anything but tiles).
- **Search**: `GET https://graph.mapillary.com/images?bbox=minLon,minLat,maxLon,maxLat&fields=…&limit=N`.
  - The box must be **under 0.01 square degrees** (about 11 × 8 km at 45°N).
  - `limit` is at most 5000. The answer is the `limit` images **nearest the box's centre**, with
    no paging (paging works only with `creator_username`).
  - With a filter (`start_captured_at`, `is_pano`, `make`, …) the search gives up with error
    100 after checking 15 000 images without finding `limit` matches.
  - So: **ask without filters, filter here**, and treat an answer of exactly `limit` images as
    "this box is full": split it in four and ask again. An answer under `limit` is the whole box.
- **Fields** (`fields=`, comma-separated):
  - when and where: `id`, `captured_at` (ms, UTC), `geometry` and `computed_geometry` (GeoJSON
    points; computed is after structure-from-motion, usually much better), `altitude`,
    `computed_altitude` (often missing outside the US and Canada);
  - which way: `compass_angle`, `computed_compass_angle` (degrees), `computed_rotation`
    (axis-angle, 3 floats);
  - the camera: `camera_type` (perspective, fisheye, equirectangular/spherical), `camera_parameters`
    (focal, k1, k2: OpenSfM's), `exif_orientation`, `width`, `height`, `make`, `model`, `is_pano`;
  - the rest: `sequence`, `creator` (`{username, id}`, for attribution), `quality_score` (0–1,
    nullable), `on_foot` (nullable);
  - the pixels: `thumb_256_url`, `thumb_512_url`, `thumb_1024_url`, `thumb_2048_url`,
    `thumb_original_url`. The docs say nothing about expiry: download them at once, never keep
    the URLs.
- **Rate limits**, per app: search 10 000/min, entity 60 000/min, tiles 50 000/day. Throttling is
  `"code": 4` ("Application request limit reached"): wait and retry.
- **Coverage tiles** (phase 2): `https://tiles.mapillary.com/maps/vtp/mly1_public/2/{z}/{x}/{y}`,
  layer `image` at z14 with `id`, `captured_at`, `compass_angle`, `sequence_id`, `is_pano`,
  `quality_score`. A complete listing with no box limits, at the cost of a protobuf (MVT) decoder.
- **Licence**: the images are CC BY-SA 4.0. A dataset made of them must credit the authors and be
  shared under the same licence; whether trained weights are a derivative is unsettled. Read
  Mapillary's terms (<https://www.mapillary.com/terms>) before the dataset leaves the lab
  (OrMaI, a publication).

## 1. The library: `src/mapillary.rs`

Pure, never touches the network, like `orthophoto.rs` and `terrain.rs`. `serde`/`serde_json` are
already dependencies (through the network descriptors), so the wasm build gains nothing.

- **The area in degrees.**
  - From a map: the box round its objects (`stats::coordinate_bounds`), `--margin` metres wider
    on every side, its corners through `orthophoto::paper_to_geographic`.
  - From the command line: `osm::BBox`, `BBox::square` and `osm_download::parse_size`, as
    `mauro osm` and `mauro tiles query` read them.
- **Query boxes.** `query_boxes(area)` cuts the area into boxes under 0.01 square degrees.
  `split(box)` quarters a box that came back full.
- **URLs.** `search_url(box, limit)` with one fixed `FIELDS` list (everything above but the mesh
  and the point cloud).
- **`Image`**: what one answer entry is, read by serde, with `position()` and `heading()` taking the
  `computed_*` value where there is one and saying which one they took.
- **Filters**, applied here:
  - dates (`--since`/`--until`);
  - panoramas (`--pano include|exclude|only`);
  - `--min-quality`;
  - inside the area's box (for a map, the box round its objects plus the margin; its exact
    outline is not checked).
- **Thinning.** `thin(images, min_spacing)`: along each sequence, in capture order, a photo is kept
  only if it is at least `--min-spacing` metres from the last one kept. Sequences shoot every
  1–3 m, so without it a dataset is mostly near-copies.
- **The answer's records.** The GeoJSON feature of an image (every field, plus the picked
  position/heading and where they came from), and the attribution text.

## 2. The download: `src/mapillary_download.rs`, and the binary: `src/bin/mauro/street.rs`

The HTTP was the binary's at first; it is the library's (2026-12-18), so that another program
(CluMaIn's datasets, whose frames go where the photos are) downloads the photos as `mauro street`
does. Native builds only (`#[cfg(not(target_arch = "wasm32"))]`, like `ureq`). A `Client` holds the
token, which its caller finds (`secrets.rs` for the binary): `search(area, size, listener)` gives
every photo of the area, `download(images, out, rectify, listener)` writes them into `out/<id>/`,
and `fetch(image, folder, rectify, listener)` writes one into any folder (a cache of its own). A
`Listener` hears the boxes searched, the photos done and the waits (`Event`), and its `cancelled`
is asked before every request and during every wait, so a job stops within a request. Errors are
`Error::Unreachable` (exit 6), `Refused` (7), `Write` (4) and `Cancelled`. The binary keeps the
options, the area, the filters, the progress bars (a `Listener`), the index, the credits and the
exit codes.

The subcommand is named after what it fetches, street-level photos, not after the one source it
has: Mapillary is the first (and for now the only) source, in its own library module, so another
one (KartaView, a city's own) would be a module beside it and a `--source` flag, not a new
subcommand.

```text
mauro street [--margin M] <map-file>
mauro street (--bbox min_lon,min_lat,max_lon,max_lat | --around lat,lon [--size 1km])
   [--out DIR] [--image-size 256|1024|2048|original] [--list]
   [--since DATE] [--until DATE] [--pano include|exclude|only]
   [--min-spacing M] [--min-quality Q] [--max N]
```

- `ureq`, an agent as `mauro ortho` builds one (`maur-o/<version>` user agent, a global timeout),
  the token in the `Authorization` header. Code 4 or HTTP 429: wait (growing) and retry; other
  errors: exit 6.
- The search first (every box, split until none is full), then the filters and the thinning, then
  the downloads. `--max` caps the downloads, spread over the area, not the first N.
- **Resumable.** A photo whose folder already has its `foto.jpg` and `metadata.json` is skipped.
  Every file is written through a temporary name and renamed (`write_atomically`, as in ortho),
  `metadata.json` last, so a folder with it is a finished one.
- Progress through `progress.rs`, so the TUI's job screen draws it too.
- **Output**, in `--out` (default `<map>_street/` beside the map, `street/` for an area), laid out
  as CluMaIn's frame folders are, one folder per photo, so the dataset step (phase 2) and the
  networks' readers find what they expect:

  ```
  <id>/foto.jpg          the photo, at --image-size (2048 by default)
  <id>/metadata.json     every field of the photo, plus the position and heading picked
                         (computed or not, and which), its source ("mapillary"), its
                         author and licence
  index.geojson          one point per photo: id, date, heading, folder; to see them in QGIS
  ATTRIBUTION.txt        the authors (creator usernames) and the licence
  ```

  A folder is named by the photo's Mapillary id rather than a running number, so a second run
  over a larger area adds folders and never renumbers them. `metadata.json` keys follow
  CluMaIn's where they mean the same thing (`photos[]` with `file` and `source`), so a frame
  reader can take it; the street-level fields are its own.

  `--list` writes `index.geojson` only, to see how many there are before downloading.

**Exit codes**, mirrored by `exit_meaning`:

| Code | Meaning |
|---|---|
| 0 | done |
| 1 | usage error |
| 2 | the map could not be read |
| 3 | the map is not georeferenced |
| 4 | an image or a record could not be written |
| 5 | no photos in the area (after the filters) |
| 6 | Mapillary could not be reached, or answered with something else |
| 7 | no token, or the token was refused |

## 3. The token: `src/bin/mauro/secrets.rs`

- Looked for in this order: `$MAPILLARY_ACCESS_TOKEN`, then the secrets file's
  `[mapillary] access_token = "…"`.
- The file: `config/secrets.toml`, found as `defaults.rs` finds `defaults.toml`
  (`$MAURO_SECRETS`, else the source tree the binary was built from). Added to `.gitignore`,
  written with mode `0600`, through `toml_edit` (already a dependency), so other keys and comments
  stay. On the cluster it is found through the shared home like the defaults.
- **The token is never a command-line argument.** A TUI screen builds a command line and runs it,
  and that line ends up in `ps`, in a job's `output.log` and in its folder. The subcommand reads the
  token itself; the TUI only writes the file.

## 4. The TUI

- **`tui/screens/street.rs`**: the form, fields named by their clap ids (help and defaults from
  clap). Beside it, a panel: whether a token is saved, and the area (the map's, or the box).
- **A secret field kind** in `form.rs`: shown masked, never part of `args()`. A key saves it into
  `config/secrets.toml`, as Ctrl+D saves a default. A form field doesn't exist for this yet.
- **`home.rs`**: one entry. It runs and waits, like `mauro ortho`: not a background job.
- **Defaults**: a `[street]` table in `config/defaults.toml` and in `tests/data/defaults.toml`.

## 5. Tests

- **Unit**, in `src/mapillary.rs`, on a hand-written answer (`tests/data/mapillary_images.json`):
  - parsing, the computed fields preferred;
  - boxes under the area limit and covering the area;
  - quartering a full box;
  - every filter;
  - thinning along a sequence.
- **Integration**, `tests/street.rs`, offline exit paths only: usage (1), a map not
  georeferenced (3), no token (7). CI never depends on Mapillary, as with `tests/add_orthophoto.rs`.
- **The TUI**: the screen opens and draws (`every_tool_opens_and_draws_its_screen`); the secret
  field never shows in `args()`.

## Phase 2

- **Labels from the map**, a `mauro net street dataset`:
  - the class at the camera, as the most frequent symbol in a radius, which absorbs the GPS error;
  - and/or the map in front of the camera, a cone turned by the heading, drawn by the renderer.

  Split by place and sequence, never by photo (`split_by_place`'s idea). Keep `captured_at`, to
  filter by year and season (leaves on or off).
- **The photos into the map**, a map part of their own as `mauro contours` writes one, with a
  rotatable point symbol turned by the heading.
- ~~Panoramas cut into perspective views~~: done, for every picture (`src/rectify.rs`, see the
  README's `mauro street`). Still open: a photo leaning a lot comes out much narrower than its
  lens, since its level view must fit inside it whole; letting a little black into the corners
  would keep more of it.
- **Coverage tiles**, where the box search is too slow for a large area.

## Decisions (2026-12-18)

- **Name**: `mauro street`, not `mauro mapillary`: named after what it fetches, so another
  source is a `--source`, not a new subcommand. The library module stays `mapillary.rs`, the
  source's own.
- **Where the token lives**: `config/secrets.toml` in the source tree, git-ignored, rather than
  `~/.config/mauro/`. Its table is the source's (`[mapillary]`), not the subcommand's.
- **Metadata layout**: CluMaIn-style, a folder per photo with `foto.jpg` and `metadata.json`,
  ready for the dataset, plus one `index.geojson` to look at them all, rather than one GeoJSON
  alone.
