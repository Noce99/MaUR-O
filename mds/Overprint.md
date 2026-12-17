# Overprint: is a course printed on this map?

A third family of networks in `mauro net`, beside `image_to_omap` (the U-Net and the tree
that read a rendered map back) and `photo_to_map` (aerial photos). This file was the plan, decided on
2026-12-08; it is built, and its first run is below.

It is step 1 of a larger plan kept in OrMaI:
[RGB_ORIENTEERING_DATASET_CREATION.md](https://github.com/Noce99/OrMaI/blob/main/RGB_ORIENTEERING_DATASET_CREATION.md).
The plan is to make OrMaI's 143 682 Livelox map images (432 GB) into clean, segmented RGB
maps: where a map's terrain is, and the printed course taken off it. The network here
says which maps have a course printed on them. It is used twice later on:

- to find more clean maps (those it is very sure of);
- to send only the maps with a course through the course cleaner (step 3).

A course it misses leaves a map dirty, and a clean map it flags only costs time, so its
threshold leans towards finding every course.

## Status

| Piece | Where | State |
|---|---|---|
| Dataset reader | `src/net/overprint/data.rs` | done |
| Course renderer | `src/overprint.rs` (on `course::layout`), `src/net/overprint/synthetic.rs` | done; the looks still to be tuned by eye |
| `mauro net overprint show` | `src/bin/mauro/net_overprint_show.rs`, its TUI screen | done |
| The network | `src/net/overprint/net.rs`, `networks/overprint/has_course/0.1.json` | done |
| Batches | `src/net/overprint/batches.rs` | done: whole maps, landscape, on 512-px canvases |
| `mauro net overprint train` | `src/net/overprint/training.rs`, `src/bin/mauro/net_overprint_train.rs`, its TUI screen, `sbatches/overprint_train.sbatch` | done; a first run, below |
| Evaluation | `src/net/overprint/evaluate.rs` | done, at the end of every run |

## The first run (2026-12-08)

`trainings/HasCourse_2026_12_08__14_35_39`: every default (40 epochs, batches of at most
6 maps and 6 Mpx, `--max-pixels` 5 Mpx, rate 0.001, sharpness 8, recall 0.98), on the RTX
4060 Ti. About 4.5 minutes an epoch; it stopped early at epoch 36, ten epochs after its
lowest validation loss (epoch 26, 0.186), in 2 h 40 min.

| Split | Maps | Courses | AUC | AP | Recall | Precision | Accuracy | Mistakes |
|---|---|---|---|---|---|---|---|---|
| val | 102 | 23 | 98.8% | 95.8% | 100% | 79.3% | 94.1% | 6 clean flagged |
| test | 203 | 45 | 97.5% | 92.8% | 88.9% | 81.6% | 93.1% | 5 courses missed, 9 clean flagged |

At the threshold chosen on val (0.321, the lowest val course's chance):

- **It ranks well, but the threshold does not carry over.** All 23 val courses are found;
  on test 5 of 45 are missed. With 23 courses, the 98% recall threshold is set by the one
  lowest course, so it is as noisy as that course. Two of the five misses are just below
  it (0.31), three well below (0.25, 0.11, 0.10).
- **The validation loss jumps from epoch to epoch** (0.19 to 0.40 between epochs 26 and
  35, val accuracy between 68% and 96% before epoch 24), while the training loss falls
  smoothly. 102 val maps is a small, noisy judge for early stopping and the best epoch.
- **The misses are photos of paper maps.** The two worst (0.10 and 0.11) are phone photos
  of printed Chinese sprint maps: paper not flat, uneven light, a dark, brownish red course
  with thin lines. The renderer draws onto clean scans only, never in a photo's light, and
  its colours are magenta to violet: nothing that dull or that red.
- **The false alarms are red and purple map content.** The worst (0.67, 0.62) are clean
  maps with thick red or pink borders (out of bounds, the map's edge) and purple
  cross-hatched forbidden areas, which the heat map lights up along their whole length.
  Forbidden areas are printed in overprint purple; on a map with no course they are
  `clean`, and the renderer's own hatched areas teach the opposite.

What to try next:

- Course looks closer to the misses: darker and redder colours (towards brown-red), and
  photo-like changes to the whole synthetic map (perspective, uneven light, colour cast),
  so a photo is not a sign of "no course".
- Negatives with red and purple: clean maps with red lines or purple hatching drawn onto
  them and no course, labelled clean, with an all-zero mask, so the network learns that
  a course is circles and legs and not just the colour.
- A steadier judge: pick the best epoch by validation AUC/AP rather than loss, or
  validate on val plus test with cross-validation; the threshold from a smoothed estimate
  rather than the single lowest course.

## The pieces

| Piece | What it does |
|---|---|
| Dataset reader | Reads OrMaI's zip (below). |
| **Course renderer** | Draws a course onto a map image, with a different look each time. Step 3 (the cleaner) will use it too, so it belongs in the library, not in the training code. |
| `mauro net overprint show` (or similar) | Draws synthetic samples to look at before training, like `net show-batches`. |
| `mauro net overprint train` | Trains `overprint/has_course`. A TUI job like the other trainings, with an sbatch if it runs on Slurm. |
| Evaluation | The threshold on val, then recall and precision on test; the mistakes in a CSV. |
| `networks/overprint/has_course/0.1.json` | Its descriptor, through `mauro net describe`. |

The names are suggestions; follow what MaUR-O already does.

## The dataset: OrMaI's zip

Made on the server with `ormai dataset overprint`, copied with `scp`:

```bash
scp server:/srv/media/ormai/datasets/overprint-v1.zip .
```

`overprint-v1.zip` is 2.2 GB, stored uncompressed (the PNGs are compressed already).
`manifest.json` describes every file. Its contents:

| File | What |
|---|---|
| `manifest.json` | version, date, OrMaI's commit, `dpi` (150), `seed`, the counts per split, a description of every file |
| `labels.csv` | one map per line (columns below) |
| `images/<key>.png` | the map, RGB, transparency flattened onto white |
| `courses.json` | the course library |
| `own/<key>.json` | the courses run on that very map, in its image's pixels |

**The answers** were given by hand on OrMaI's `/label/overprint`: 1025 answers about a
uniform random sample of the maps. 1013 are in the zip (the 10 "skip" and 2 "not a map"
are not):

| | Course | Clean |
|---|---|---|
| train | 155 | 553 |
| val | 23 | 79 |
| test | 45 | 158 |

"Course" means any part of one: circles, lines, numbers, or the control description table
alone.

**`labels.csv` columns:**

- `key`: OrMaI's id of the map, also the image's file name.
- `answer`: `course` or `clean`.
- `split`: `train`, `val` or `test`.
- `group`: maps that overlap on the ground share it. Splits are made by whole groups, so
  the same terrain from two events never sits on both sides; 901 groups, the largest of 6.
- `sha256`: of the original image.
- `livelox_id`, `dir`: where the map comes from.
- `scale`: e.g. 10000, empty if unknown.
- `px_per_m`: of the original image.
- `orig_width`, `orig_height`: the original image's size.
- `width`, `height`: the zip image's size.
- `px_per_mm`: **pixels per millimetre of paper in the zip image**; empty when unknown.
- `resize`: `paper` (brought to 150 dpi, 898 maps), `none` (already at or below 150 dpi,
  or small; 103 maps), `long_side` (paper size unknown, long side cut to 2480 px; 12 maps).
- `own_courses`: how many courses `own/<key>.json` holds.

**Images at a fixed paper resolution**: 150 dpi, so 5.9 px/mm and a 5 mm circle about
30 px, whatever the map's scale. A few maps are at a lower resolution (`resize` = `none`),
and `px_per_mm` always gives the true value. The renderer draws in paper millimetres, so it
must use each image's own `px_per_mm`. When that is empty, assume something plausible
(e.g. 4–6 px/mm). The median paper long side is 286 mm (about A4), the largest image
23 Mpx.

**`courses.json`, the course library**: 5330 Livelox courses from 5000 random classes,
each course once, with a median of 15 controls.

```json
{"id": 0, "class": "2026/…/H45C_1192886", "name": "D35C H45C", "scale": 10000,
 "controls": [{"x": 15.87, "y": -40.43, "kind": "start", "code": "S1"},
              {"x": 41.32, "y": -43.04, "kind": "control", "code": "131"}, …]}
```

- Controls are in running order.
- `x`, `y` are in **millimetres of paper as printed** (at the course's own `scale`):
  x east, y south, around the course's middle.
- `kind` is `start`, `control` or `finish`.

To put a course on another map, take it in millimetres, then rotate it, shift it, mirror
it and scale it by ±20%. A sprint course then stays a sprint course on a 1:10 000 map.
There is no terrain mask yet (that is step 2), so a course may fall on the legend or the
margin. That does not matter for this network: a course over the legend is still "course".

**`own/<key>.json`, a map's own course**: 545 maps have one, 514 of them answered clean.
Those are the maps Livelox shows clean because its viewer draws the course over them.

```json
{"key": 82627265465250, "courses": [{"class": "2023/…/H65_622582", "name": "…",
 "controls": [{"x": 431.2, "y": 905.7, "kind": "start", "code": "S1"}, …]}]}
```

- `x`, `y` are pixels of `images/<key>.png`, mapped through the map's georeference, so a
  few metres off is normal.
- On a clean map, this course goes onto the real ground. Prefer it when a map has one,
  and use the library for the rest.

## The course renderer

It draws in paper millimetres, converted with the image's `px_per_mm`, and the ranges are
wide on purpose, because maps show everything:

| Element | IOF | Drawn |
|---|---|---|
| Control circle (diameter) | 5–6 mm | 3.5–9 mm |
| Start triangle (side) | 7 mm | 4.5–11 mm, pointing along the first leg |
| Finish | circles of 5 and 7 mm | the two sizes varied apart |
| Line width | 0.35 mm | 0.15–0.8 mm, sometimes different for circles and legs |
| Control numbers | about 4 mm | 2.5–7 mm, several fonts, sometimes with a white halo, placed off the legs |

- **Colour:** magenta and purple over their whole range (faded or bright, redder or
  bluer), and **black** in 10–15% of the samples. Opacity 0.4–1, printed opaque or
  multiplied over the map.
- **Shape:** legs cut at the circles; sometimes no legs (score, or circles only); legs
  broken over details; numbers or none.
- **Print:** a slight blur, a colour slightly off register, scanner halftone, JPEG
  matching the map's own look.
- **Extras:** a made-up control description table (a grid with the course's codes and
  random symbols; the GPX has no descriptions), sometimes alone without circles, in a
  corner or the margin; forbidden areas (hatching); words like "Start" or the course's
  name.
- **The clean map itself is not degraded.** Step 3's cleaner must give its real look back.
- **A mask of everything drawn** comes out with the image: this network uses it below,
  and step 3 needs it.

## The network: `overprint/has_course`

- **A small fully convolutional network, trained from scratch:** strided convolutions down
  to 1/16, giving a **heat map** of "course here".
- The heat map is pooled by its maximum (or a soft maximum) into the map's probability.
- **The heat map is trained twice:**
  - with the map's yes/no, on every map;
  - pixel by pixel on synthetic maps, where the renderer's mask says where the course is.
  The second matters because there are only 155 real course maps to train on. The heat
  map also shows a reviewer where the network saw a course.
- **Whole maps fit the GPU** (RTX 4060, 16 GB): an A3 sheet at 150 dpi is about
  2500×1750 px, an A2 about 3500×2500. Use batches of 2–6, maps of similar size together.
  As built: maps larger than 5 Mpx are scaled down, and a batch never holds more than
  8 Mpx, padding included, because past that burn's CUDA matrix product asks for more
  blocks than a grid holds.

**What it trains on:**

- **Real maps, always whole.** A crop of a real course map may hold none of its course,
  and then its label is wrong.
- **Synthetic maps:** the train split's clean maps with a course drawn on, a new course and
  a new look every epoch. They may be cropped, since where their course lies is known.
- **Pairs:** a clean map stays a negative as well as giving its synthetic positive, so the
  network learns the course and not the kind of map.

**Validation and test hold real maps only.** Synthetic courses are for training only.

**How it is judged:**

- The threshold is chosen on val for a high recall, say 98% of the courses found.
- Recall and precision are reported on test at that threshold.
- The test set's mistakes are written to a CSV (key, answer, probability), to be looked
  at by hand in OrMaI.

Inference on all 143 682 maps is a later question. The images are on the server, which
has no GPU: either this network runs there on the CPU, or the images are sent here already
reduced.
