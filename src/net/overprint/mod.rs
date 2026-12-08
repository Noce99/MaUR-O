//! A network which says whether a course is printed on a map: circles,
//! lines, numbers, or only the control description table. The plan is
//! `mds/Overprint.md`.
//!
//! It is trained on OrMaI's overprint dataset ([`data`]): about a thousand
//! maps answered by hand, too few courses among them to learn from alone, so
//! the clean ones also get a course drawn onto them
//! ([`crate::overprint`]) — a new one, in a new look, every time.
//!
//! ```bash
//! # Look at what the drawn courses look like before training on them.
//! cargo run --release -- net overprint show dataset/overprint-v1 samples
//! ```

pub mod data;
pub mod synthetic;
