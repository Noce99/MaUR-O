//! A network which says whether a course is printed on a map: circles,
//! lines, numbers, or only the control description table. The plan is
//! `mds/Overprint.md`.
//!
//! It is trained on OrMaI's overprint dataset ([`data`]): about a thousand
//! maps answered by hand, too few courses among them to learn from alone, so
//! the clean ones also get a course drawn onto them
//! ([`crate::overprint`]) — a new one, in a new look, every time.
//!
//! The network ([`net`]) answers with a heat map at a sixteenth of the map,
//! pooled into the map's chance; [`batches`] feeds it whole maps, a few
//! canvas sizes only; [`training`] runs the training and [`evaluate`] scores
//! the best epoch: a threshold chosen on the validation maps, the test maps
//! scored at it.
//!
//! ```bash
//! # Look at what the drawn courses look like before training on them.
//! cargo run --release -- net overprint show dataset/overprint-v1 samples
//! # Train, then score.
//! cargo run --release -- net overprint train dataset/overprint-v1 trainings
//! ```

pub mod batches;
pub mod data;
pub mod evaluate;
pub mod net;
pub mod synthetic;
pub mod training;
