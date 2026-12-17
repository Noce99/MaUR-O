# Photo + OpenStreetMap: a second input to the photo network

`mauro net photo train` today reads one aerial photo per frame and answers with the classes
of a simplified map. The new dataset (`dataset/aereo_to_map/dataset-issprom-256m-0.5mpx-seed1999-10000-all-osm-*.zip`)
gives each frame two more things: **several photos** of it, from different sources and years,
and **OpenStreetMap's own idea of its classes** (`osm-classi.png`). OpenStreetMap is there almost
everywhere, so the network should use it, without learning to copy it and stop looking at the
photo. Planned on 2026-12-17.

## Status

| Piece | Where | State |
|---|---|---|
| Reading the new frames (photos list, OSM classes) | `src/net/photo/data.rs` | done |
| Photo sampling per epoch, fixed photo for validation | `src/net/photo/data.rs` | done |
| OSM corruption and modality dropout | `src/net/photo/osm_augment.rs`, `data.rs` | done |
| OSM branch and fusion by sum | `src/net/photo/osm.rs`, `unet.rs` | done |
| Skipping the encoders of switched-off inputs | `unet.rs` | done |
| Validation in three modes, OSM-copy baseline | `training.rs` | done |
| Warm start from a photo-only run | `training.rs` | done |
| Score per photo source | `training.rs` (after the run) | done |
| Flags, defaults, TUI screen, docs | `src/bin/mauro/net_photo_train.rs`, `config/defaults.toml`, `tests/data/defaults.toml`, `tui/screens/`, `README.md` | done |
| Descriptor | `networks/photo_to_map/resnet_unet/0.4.json` | done |
| Inference: runs with an OSM branch read photos with OSM, without, or OSM alone | `predict.rs`, `osm_classes.rs`, `world_file.rs` | done |
| **Later:** OSM at inference (download, rasterize to classes as the dataset did) | `mds/PhotoOsmInference.md` | done |
| **Later:** loss weighted up where OSM disagrees with the ground truth | — | future idea |

## The dataset

One folder per frame, as before, everything 512×512 at 0.5 m on one grid:

```
00001/  classi.png  classi_colori.png  mappa.png  metadata.json
        foto-<source>.jpg …          one to five of them (foto-google.jpg, foto-it-bologna-2026.jpg, …)
        osm-classi.png  osm-classi_colori.png  osm.json
```

- `metadata.json` lists the photos in `photos[]` (`file`, `source`, `years`, native `pixel_m`),
  where the older datasets had one `photo` and a `foto.jpg`.
- `osm-classi.png` uses the ground truth's classes (`classes.json`: each class's `osm` rules):
  `0` where OSM has nothing of a class. It is drawn with `mauro osm`'s rules for the symbol set's
  standard.
The ground truth still comes from real orienteering maps (`classi.png`). Class weights (median
frequency) are still computed on it alone.

### What is in it (checked 2026-12-17)

- 10 000 frames, **every one with `osm-classi.png`**. OSM never uses `255`: it has classes
  off the map too, where the ground truth is `255` and the pixel is ignored anyway.
- Photos per frame: 1 → 717, 2 → 239, 3 → 4379, 4 → 64, 5 → 4568, 6 → 32, 7 → 1.
- Sources: `google` 10 000 (every frame, and the only photo of the 717),
  `it-emilia-romagna-2023` 9067, `it-emilia-romagna-2020` 9028, `it-bologna-2026` and
  `-2025` 4612 each, `it-veneto-2024` 237, `it-pcn-2006` 61, `it-pcn-2012` 10.
  Drawn uniformly per frame, Google is about a third of the photos seen.
- **OSM against the ground truth** (150 random frames, pixels off the map left out):

  | class | GT share | OSM share | IoU | where OSM puts the GT's pixels |
  |---|---|---|---|---|
  | background | 0.002 | 0.057 | 0.01 | — |
  | buildings | 0.198 | 0.187 | 0.61 | 74 % buildings, 21 % private |
  | open land | 0.200 | 0.191 | 0.43 | 58 % open, 23 % private |
  | private | 0.275 | 0.355 | 0.41 | 66 % private |
  | water | 0.018 | 0.015 | 0.56 | 65 % water, 25 % background |
  | paved | 0.189 | 0.142 | 0.44 | 54 % paved, 30 % private |
  | vegetation | 0.118 | 0.054 | 0.22 | **26 % vegetation, 30 % open, 24 % private** |

  Pixel accuracy 0.59, **mIoU 0.38** (0.44 without the background). For comparison, the last
  photo-only run on the older dataset (`PhotoUNet_2026_12_08__10_42_17`, epoch 20) had a
  validation mIoU of 0.44 and a pixel accuracy of 0.76. The two numbers are not directly
  comparable: different frames, and the background counted.

What this says for the plan:

- OSM is a good prior for buildings and water, a rough one for the rest. Its typical mistake is
  *coarse landuse*: `landuse=residential` drawn over buildings, streets and gardens (private
  over-predicted by eight points), and vegetation mapped as open or not at all. **Vegetation
  needs the photo.** The copying risk is real but bounded: copying gets 0.38.
- These are natural errors of OSM, already in every sample, so they need no synthetic
  corruption. The corruptions above add the other kind, missing data.
- Google being in every frame makes `--source-weight google=<w>` worth trying early.

## Decisions

### Input encoding of OSM

A **one-hot of 7 channels** (the background and the six classes). **OSM switched off is all
seven channels at zero**, which is unlike "OSM says background" (channel 0 at one). There is no
constant "present" channel for now. It is easy to add later if we want to compare the two.

### Augmentation of OSM

The geometry follows the photo and the ground truth: the same crop and the same mirror. The
colour changes leave it alone. A sample that keeps OSM is then **partially corrupted**, with
chance `--osm-corruption` (default 0.5), by one or more of the following (each chosen half the
time, at least one). Erasing, cutout and erosion set pixels to **background**, because that is
how missing OSM data looks in reality; dilation and the shift move edges, as OSM drawn a little
off does:

- **erasing a class**: every pixel of one random class present in the frame becomes background
  (no buildings mapped, no vegetation mapped);
- **cutout**: a few random rectangles become background;
- **erode / dilate** one class by 1–2 px (erosion to background, dilation over its neighbours);
- **shift**: the whole OSM grid moved by an integer offset of **at most `--osm-shift` px**
  (default 2 px = 1 m) on each axis, with its own chance. The pixels it uncovers become
  background. It stays very small on purpose: real misregistration is small, and a bigger one
  would only be noise to the network.

### Modality dropout

Per sample, in training:

| | chance |
|---|---|
| OSM off | `--osm-dropout`, default 0.30 |
| photo off | `--photo-dropout`, default 0.15 |
| both off | **never** (photo-off is drawn only among samples that keep OSM) |

A frame without `osm-classi.png` always has OSM off, so the old datasets still train as they do
today. (The new dataset has none such.)

### The network: an OSM branch, fused by sum

The photo encoder (ResNet + full resolution branch) is untouched, so ImageNet weights load as
today. Beside it there is a **light OSM encoder**: a `DoubleConv` at full resolution, then a
halving and a narrow `DoubleConv` at each scale down to H/32 (widths of the order of 16, 32,
64, 128, 128, 256). This is far less than the ResNet: OSM is already semantic.

At each of the six scales the OSM features go through a **1×1 convolution to the width of the
photo's tensor at that scale, initialised at zero (weights and bias)**, and are **added** to it:

```
photo ─┬─ stem (H/2) ─ stage1 (H/4) ─ stage2 (H/8) ─ stage3 (H/16) ─ stage4 (H/32)
       │     +            +             +              +               +
       │     │            │             │              │               │
osm ───┼─ o1 (H/2) ─── o2 (H/4) ──── o3 (H/8) ──── o4 (H/16) ───── o5 (H/32)
       │                                                               │
       full (H) + o0 (H)                                    sum ─► pyramid ─► decoder
```

At the deepest scale the sum comes **before** the pyramid pooling, so OSM's global context
("this is all residential") reaches the pyramid too. Summing rather than concatenating keeps
every layer of the photo-only network the same shape, which is what makes the warm start
possible. With the projections at zero, a freshly built network computes exactly what the
photo-only one does.

### Skipping a switched-off input

- **Photo off:** the batch indices that have a photo are selected (`select` on the batch axis).
  Only those go through the ResNet and the full resolution branch. The results are written back
  into zero tensors of the whole batch (`select_assign`). A batch with every photo off skips the
  encoder entirely. The ResNet's BatchNorm statistics therefore only ever see real photos.
- **OSM off:** the same, for the OSM branch. Its `DoubleConv`s (BatchNorm) only see samples that
  have OSM. For a sample with OSM off nothing is added, so it is computed exactly as by the
  photo-only network.
- The mask of which input each sample has travels in the batch (`PhotoBatch`: two `[B]` bool
  or int tensors, or index lists).

### Several photos per frame

- **Training:** an epoch is one pass over the **frames**, not over frame×photo pairs, so places
  with five sources do not weigh five times as much. Each epoch draws one of the frame's photos,
  uniformly by default. There are two flags for the sources: `--photo-sources` (only these
  sources are used) and `--source-weight <source>=<w>` (repeatable, e.g. `google=0.5`, to see
  how much Google, which is everywhere, matters).
- **Validation:** one **fixed** photo per frame, chosen deterministically from the seed and the
  frame, so validation losses stay comparable from epoch to epoch.
- The split by place is unchanged: every photo of a frame is on the frame's side.
- Colour jitter and blur stay. The variety of sources is a better augmentation, so the jitter
  could be lowered later.

### Validation in three modes

The validation set is **each validation frame three times**, once per mode: photo + OSM,
photo only, OSM only. Since the three modes are equally many, the validation loss that burn
already uses for the best epoch and for patience is **the mean of the three modes' losses**, so
the chosen checkpoint has to work without either input. Frames without OSM have the photo-only
mode alone.

The metrics per mode are the loss, mIoU and per-class IoU (metrics that filter the batch by its
mode tag), named `[photo+osm] Loss`, `[photo] Mean IoU`, `[osm] IoU <class>`: the mode first, so
that the TUI's monitor does not take them for the run's loss or for a class.

The **OSM-copy baseline** is computed once at the start: IoU and mIoU of `osm-classi.png`
against `classi.png` on the validation frames. It is written to the run folder
(`osm_baseline.json`) and printed. It is the number the network has to beat in the photo + OSM
mode. A run that only matches it has learnt to copy.

### Warm start

`--warm-start <run>` starts from a photo-only run's best weights:

1. read the run's `training.json`. Its backbone, full channels, decoder widths, pyramid and
   classes (names, in order) must match this run's, or the run refuses to start (usage error).
   A run that already has an OSM branch is fine too: its branch is kept;
2. build that network without the OSM branch and load the weights into it;
3. attach a freshly built OSM branch whose projections are at zero.

At the first step the network computes exactly what the old run did, and it learns OSM as a
correction. The encoder learning-rate group is kept as it is. The OSM branch is in the
decoder's group.

### Score per photo source

After the run, the best epoch reads **every photo** of every validation frame (not only the fixed
one), in the photo + OSM and photo-only modes, and is scored per `source` as
`scores_by_source.csv`. This tells us whether some source (old years,
other sensors) reads worse.

## Compatibility

- The loader reads `metadata.photos[]` and falls back to `foto.jpg` (then a frame has one photo,
  source `foto`). `osm-classi.png` is optional.
- `PhotoTrainingConfig` gains `osm: bool` (with an OSM branch or not) and the new
  hyperparameters. A `training.json` without `osm` reads as `false`, so old runs still load
  (`PhotoTrainingConfig::from_json`, as it already does for the pyramid).
- `PhotoUNet` gains `osm: Option<OsmBranch>`, `None` for old runs. `forward` takes the photo, an
  optional OSM tensor and the two masks. Existing callers pass none.
- `predict.rs` loads both kinds of runs. Until the inference to-do, an OSM run reads photos with
  OSM off, which (see above) is the photo-only path of that network.

## CLI (`mauro net photo train`)

| flag | default | what |
|---|---|---|
| `--no-osm` | OSM read when the dataset has `osm-classi.png` | train on the photos alone (one negative switch, as `--no-flip`) |
| `--osm-dropout` | 0.30 | chance a training sample has OSM off |
| `--photo-dropout` | 0.15 | chance a sample that keeps OSM has its photo off |
| `--osm-corruption` | 0.5 | chance a sample that keeps OSM is partially corrupted |
| `--osm-shift` | 2 | the largest shift of OSM, pixels (0 = never shifted) |
| `--photo-sources` | all | only these photo sources |
| `--source-weight` | none | `<source>=<w>`, repeatable or a comma list: how often a source is drawn |
| `--warm-start` | none | a photo-only run to start from |

As `CLAUDE.md` asks: every default goes in `config/defaults.toml` and `tests/data/defaults.toml`,
the screen `tui/screens/net_photo_train.rs` gets the new fields (`Field::arg`), and the module's
doc comment, `exit_meaning` and the README's Usage section are updated by hand. The precise
naming of the switch (`--osm`/`--no-osm` vs one boolean arg) follows whatever the other boolean
flags of the subcommand already do.

## Descriptor

`PhotoUNetConfig::describe` describes the OSM branch, its projections and the sums when `osm` is
on. `forward_tapped` taps every new tensor under its edge's name. `mauro net describe` registers
`networks/photo_to_map/resnet_unet/0.4.json`, committed with the change.
`the_descriptor_matches_the_forward_pass` covers both configurations.

## Tests

- **Data:** a frame with several photos and OSM is read; one with only `foto.jpg` and no OSM is
  read too. The training draw never switches off both inputs. The validation photo of a frame is
  the same from epoch to epoch. Erasing, cutout and erosion keep the shape and only ever write
  background; dilation only writes its class. The shift never exceeds `--osm-shift`. Crop and mirror move photo, OSM and ground truth together.
- **Network:** with the projections at zero the output equals the photo-only network's on the
  same weights (warm start equivalence). A sample's output does not depend on the other samples
  of its batch being photo-off or OSM-off, in eval mode (the select/assign is right). A batch
  with every photo off runs. Old `training.json`s load.
- **CLI:** `--warm-start` on a run with other classes or widths is a usage error. The existing
  defaults and TUI tests still pass with the new keys.

## Order of the work

1. `data.rs`: the photo list, OSM reading, the sampling, the validation photo, the batch's masks.
2. `data.rs`: the corruption and the dropout, with their tests.
3. `osm.rs` + `unet.rs`: the branch, the sums, the skipping. Then `describe`/`forward_tapped`, the
   descriptor and the network tests.
4. `training.rs`: config fields, validation ×3 with per-mode metrics, the baseline, the warm
   start, the score per source.
5. The binary, the defaults, the TUI screen, the README. Then `predict.rs` loading OSM runs.
6. A short run on the new dataset (photo + OSM from scratch, and warm started) on the GPU node
   (`sbatches/`), to compare against the photo-only run and the baseline.

## Later: what was left out of this plan on purpose

These come after the steps above, in no fixed order. They are written down here so they are not
lost.

### Inference

- **Fixes to inference** (`mauro net photo image-to-map`, `predict.rs`): the to-do that was
  already open before this plan.
- **OSM at inference.** For an area of any photo:
  - download OSM (`osm_download.rs` + the binary's HTTP, as `mauro osm --download` does);
  - draw it with `mauro osm`'s rules for the symbol set's standard (`osm_convert.rs`);
  - rasterize it into the classes of the run's `classes.json` (each class's `osm` rules,
    `osm_rules`; each pixel the class of the topmost area or line of a class, in the order of
    the map's colours; `0` where nothing of a class is), on the grid the photo is read on.

  It has to be drawn **exactly** as the dataset generator drew `osm-classi.png` (same rules,
  same colour order, same line widths), or training and inference disagree. Check first what
  the generator uses for this step: ideally both run the same MaUR-O code.
- **Each input optional at inference:** a photo without OSM (OSM off, already possible after
  this plan), OSM without a photo (photo off: a map of the area from OSM alone, read by the
  network), or both. The flags of `image-to-map` say which.

### Training

- **A heavier loss where OSM disagrees with the ground truth**, to strengthen the signal that
  pushes the network to look at the photo. To be tried only after measuring how much the plain
  dropout and corruption already do, since it may bias the network against OSM where OSM is
  right.
- **A constant "present" channel** per input, against the all-zeros encoding chosen here, to
  compare the two.
- **Tuning the chances** (`--osm-dropout`, `--photo-dropout`, `--osm-corruption`,
  `--osm-shift`) on the first runs, and **lowering the colour jitter** if the variety of the
  photo sources already does its work.
- **Following the score per source**: drop, or weigh down, sources that read clearly worse
  (old years, a different sensor), and try `--source-weight google=<w>` below one.
