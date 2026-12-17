//! A network which says where a map's terrain is: what the map draws of the
//! ground, without its margins, nor the title, legend, logos or control
//! description table where they have a background of their own (printed
//! straight onto the map, they are terrain). The plan is `mds/Terrain.md`.
//!
//! It is trained on OrMaI's terrain mask dataset ([`data`]): masks drawn by
//! hand, a few dozen to a few hundred, too few to learn from as they are, so
//! each is changed into a new sample every time it is read ([`augment`]):
//! laid on a new sheet, given boxes, a course or a description table, turned,
//! tilted, cropped, printed and scanned again — the mask changed with it.
//!
//! ```bash
//! # Look at the samples before training on them.
//! cargo run --release -- net terrain show dataset/mask-v1 samples --split test
//! ```

pub mod augment;
pub mod batches;
pub mod data;
pub mod evaluate;
pub mod net;
pub mod predict;
pub mod shapes;
pub mod training;
