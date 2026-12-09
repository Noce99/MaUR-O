# Terrain: where is a map's terrain?

A fourth family of networks in `mauro net`, beside `image_to_omap`, `photo_to_map` and
`overprint`. Given a picture of a map, it says which pixels are the map's terrain. It is step 2
of the plan kept in OrMaI:
[RGB_ORIENTEERING_DATASET_CREATION.md](https://github.com/Noce99/OrMaI/blob/main/RGB_ORIENTEERING_DATASET_CREATION.md).
Started on 2026-12-08.

**Terrain** is everything the map draws of the ground: white forest, magnetic north lines and
a course printed on it are included.

**Not terrain:**

- the paper's margins and its edge;
- titles, legends, scale bars, logos, sponsors and north arrows, in the margins or on a
  background of their own;
- the control description table on a background of its own, and any box printed over the map;
- the scanner's background, or the table under a photographed sheet.

A sheet with two maps, or with an inset, has two pieces of terrain, and the gap between them
is not terrain.

**What is printed over the map** is decided by what is behind it:

- with a background of its own (white paper, a coloured box, anything that is not map), it is
  a hole in the terrain, however small;
- printed straight onto the map, the map showing around it and between its strokes, it is
  terrain: control numbers and codes, the course, a title or a date written over the forest,
  a description table drawn without a background. Behind it there is map, so it is map; a later
  step, the one that cleans the map, takes it away, not this one.

## Status

| Piece | Where | State |
|---|---|---|
| Dataset reader | `src/net/terrain/data.rs` | done |
| Augmentation | `src/net/terrain/augment.rs` | done; the chances still to be tuned by eye |
| `mauro net terrain show` | `src/bin/mauro/net_terrain_show.rs`, its TUI screen | done |
| The network | `src/net/terrain/net.rs` | done: `terrain/is_terrain`, a U-Net of five halvings, one logit a pixel |
| `mauro net terrain train` | `src/net/terrain/batches.rs`, `training.rs`, `src/bin/mauro/net_terrain_train.rs` | done; a first network for proposals trained on the test masks, below |
| Evaluation | `src/net/terrain/evaluate.rs` | done: IoU, and the share of the border within 1 mm of paper of the drawn one |
| Proposals for OrMaI | `src/net/terrain/shapes.rs`, `predict.rs`, `src/bin/mauro/net_terrain_image_to_mask.rs` | done; OrMaI's `ormai propose-masks` loads them as `proposed` masks |

## The dataset: OrMaI's `mask-v<N>.zip`

Made on the server with `ormai dataset mask`, copied with `scp`, unpacked into a folder of its
own:

```bash
scp server:/srv/media/ormai/datasets/mask-v1.zip dataset/
mkdir dataset/mask-v1 && cd dataset/mask-v1 && unzip ../mask-v1.zip
```

| File | What |
|---|---|
| `manifest.json` | version, date, OrMaI's commit, `dpi` (150), the counts per split, the definition of terrain (in `mask-v1` still the older wording, "something printed over the terrain is a hole in it": the rule above is the one the masks follow), a description of every file |
| `labels.csv` | one map per line: `key`, `answer` (step 1's course or clean), `split`, `group`, `sha256`, `livelox_id`, `dir`, `scale`, `px_per_m`, `orig_width`, `orig_height`, `width`, `height`, `px_per_mm`, `resize`, `terrain` (the mask's share), `ms` (time spent drawing it) |
| `images/<key>.png` | the map, the same image as in `overprint-v1.zip` (150 dpi of paper where the scale is known) |
| `masks/<key>.png` | 8-bit grey, the image's size: 255 terrain, 0 not; each pixel decided at its centre |
| `shapes/<key>.json` | the mask as it was drawn, in the image's pixels: `base` (`all` or `none`), then `ops` in order, each a polygon (filled even-odd) that adds terrain or cuts it away |

**Splits.** Each map keeps the split it had in the overprint dataset (frozen in OrMaI's
`labels.db`). The first 50 masks drawn are of the test split: they are the **fixed test set**,
never trained on, never proposed by a network. `mask-v1` (2026-12-08) holds 40 masks, all of
them test. No training is possible until the masks of the training split come.

**A first network for proposals.** Until then, a network is trained on the test masks
themselves (`--train-split test --valid-split test`: the test maps divided by group, a fifth of
the ground watched), only to propose the training split's masks on `/label/mask`, where they
are corrected by hand. The test masks were all drawn from nothing before it, so they stay a
fair test of the networks trained afterwards on the training split alone; this first network's
own scores are not an evaluation.

```bash
mauro net terrain train dataset/mask-v1 --train-split test --valid-split test
mauro net terrain image-to-mask trainings/<run> proposals dataset/overprint-v1 --split train
```

`image-to-mask` writes each map's mask as OrMaI keeps one (`base`, then `ops`, in pixels of the
picture read: the overprint dataset's image, at 150 dpi) in `proposals/<key>.json`. Copied to
OrMaI's machine, `ormai propose-masks proposals` scales each to the map's original image and
loads it into `labels.db` as a `proposed` mask, which `/label/mask` asks about first: never over
a mask a person drew or skipped, and never for the test split (`--test` to force it).

On a 16 GB GPU (an RTX 4060 Ti) the default batch of 4 does not fit: the convolutions' buffers
run out of memory, burn's autotune is left with no kernel but its naive matmul, and that panics
with "Cube count too big". `--batch-size 1` fits, at the same resolution.

### The first network (2026-12-08)

`trainings/IsTerrain_2026_12_08__23_26_14`, on `mask-v1`'s 40 test masks
(`--train-split test --valid-split test --batch-size 1`, every other option at its default):
32 maps trained on, 8 watched. 60 epochs of 256 samples, all run (the patience of 15 was never
reached), in 2 h 41 min on the RTX 4060 Ti, about 2.7 minutes an epoch. The best epoch is 49.

| Epoch | Train loss | Valid loss | Valid IoU of terrain | Valid mean IoU |
|---|---|---|---|---|
| 1 | 0.770 | 0.649 | 82.4% | 79.9% |
| 10 | 0.167 | 0.348 | 89.2% | 88.8% |
| 30 | 0.068 | 0.093 | 97.0% | 96.8% |
| **49** | 0.051 | **0.056** | **97.9%** | **97.8%** |
| 60 | 0.052 | 0.079 | 97.2% | 97.1% |

At epoch 49, its 8 validation maps: **IoU of terrain 97.8%** (97.7% the mean of the maps', each
between 96.2% and 99.3%), and **84.1% of the drawn borders within 1 mm of paper** of the
network's (51% to 99% a map).

These numbers say the network is good enough to propose masks with. They are **not an
evaluation**: the 8 maps are test maps, of the same 40 it was trained beside, and too few to
judge by. What the run shows:

- **The area is right, the border less so.** Every map is above 96% IoU, but on the worst one
  only half of the drawn border is within 1 mm. Most of the misses are thin: a strip of blank
  margin along a sheet's edge called terrain, the edge of a legend box over the map placed a
  little off.
- **Red map content at the edge of the terrain is cut away.** On a corridor map, the red out
  of bounds areas along the terrain's edge are called not terrain. Red there looks like
  what is printed around a map, not like the map.
- **Validation is noisy.** The valid loss rises and falls by up to a half from one epoch to the
  next (0.056 at 49, 0.111 at 55) while the training loss stays flat; with 8 maps, which epoch
  is "best" is partly luck.
- **Batch size 1 only.** The default batch of 4 and a batch of 2 stopped at their first epoch
  with "Cube count too big" (above). Their jobs, `001796768565-205532083` and
  `001796768664-248645295`, are left in the jobs folder with a stale `running` state.

**Next:** `mauro net terrain image-to-mask` with this run over the training split of
`overprint-v1`, then `ormai propose-masks`, to have the training masks corrected by hand
rather than drawn from nothing. No proposals have been made yet. Once the training split's masks
come, the networks trained on them are judged on these 40 test masks.

## Augmentation

A few hundred masks are too few to learn from as they are. Every time a training map is read,
it is changed by a random `Recipe` (`augment.rs`), and the mask is changed with it. Validation
and test maps are only resized (`Recipe::plain`).

Every step keeps the rule above. A box pasted over the terrain is a hole in the mask. A course
drawn onto the terrain is not. Pieces of other maps (*donors*) come from the training split only.

| Step | Chance | What |
|---|---|---|
| New sheet | 0.25 | The terrain's box is cut out and laid on fresh paper (white to yellowish). The margins are 2–8 mm (in 30% of cases) or 8–45 mm. In 30% of new sheets a second map is laid beside it or under it, 3–25 mm apart. 1–5 pieces of other maps' margins are put in the margins. |
| Boxes over the terrain | 0.4 | 1–3 pieces of other maps' margins (titles, legends, logos: 12–70 mm wide, with some ink and no terrain) are pasted onto the terrain. Half of them get a dark frame. Each is a hole in the mask. |
| A course | 0.35 | 5–20 controls on the terrain, drawn in a random `overprint::Look` without its description table. The mask does not change. |
| A description table | 0.2 | Drawn by the same renderer. On white (70%), its box is a hole in the mask; straight onto the map, the mask does not change. |
| Quarter turns, mirror | 0.5, 0.3 | All eight orientations of the square. |
| Tilt | 0.3 | Up to ±8° (a scan, a photo). The canvas grows, and what shows around the sheet is the background: white, grey or near black. That background is not terrain. |
| Crop | 0.35 | 55–100% of each side is kept. A crop without margins is all terrain, as some maps are. |
| Size | always | The long side is 0.8–1.25 times `--long-side` (1024). |
| Print | each on its own | Brightness ±0.1 (0.6), contrast 0.8–1.2 (0.6), gamma 0.8–1.25 (0.4), saturation 0.6–1.25 (0.4), grey (0.05), hue ±8° (0.25), yellowed paper (0.25), a shadow across the sheet (0.15), blur σ 0.3–1.2 px (0.25), noise σ 2–8 (0.25), JPEG 35–90 (0.3). |

The hue moves little on purpose. The standard's colours are what tell a map from the paper
around it.

Everything before the last resize is done at the map's own size, brought down to at most
twice `--long-side` first. Lengths are in mm of paper, at each image's `px_per_mm` (4 to 6 px
per mm, picked at random, where the scale is unknown). A donor is brought to the map's paper
resolution before a piece is taken from it.

**Left out on purpose:**

- Elastic warps: nothing in the collection looks like that.
- Mixup: its blended labels mean nothing here.
- Made-up corridor maps: whether the blank around a corridor is terrain is not settled even by
  hand.

## `mauro net terrain show`

```bash
mauro net terrain show dataset/mask-v1 terrain_samples --split test -n 24
```

It writes each sample, its mask, the two drawn over each other (red where there is no
terrain) and `samples.json`, which holds every sample's recipe and donors. `--plain` only
resizes. On a laptop's CPU a sample takes about 0.9 s at a long side of 1024.
