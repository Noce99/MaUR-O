//! A U-Net trained to read a rendered orienteering map back into the symbols
//! it was drawn with.
//!
//! The rest of this crate turns a map file into a picture. This goes the
//! other way: given the picture, which of the symbol set's opaque areas is
//! each pixel, and at what angle was its fill pattern turned. It is the
//! same question a person answers by looking at a legend, and the training
//! data for it is not a survey anybody had to label — `mauro net dataset`
//! draws a map out of a list of decisions and writes the list down beside the
//! image, so the answers were known before the question existed.
//!
//! ```bash
//! # A few hundred maps, all ground cover, drawn and labelled.
//! cargo run --release -- net dataset \
//!     --just-opaque-areas -n 300 maps/ISOM_10k.omap dataset
//!
//! # And a network read off them. Each run writes its own timestamped folder
//! # under `trainings/`.
//! cargo run --release -- net train dataset trainings
//! ```
//!
//! Three pieces, and they are meant to be read in this order:
//!
//! * [`data`] turns the folder on disk into batches of tensors — which is
//!   mostly a story about cropping, because a map is 1650 pixels square and a
//!   U-Net is not;
//! * [`unet`] is the network, and what its output channels mean;
//! * [`training`] is what it is scored on and the loop which improves it;
//! * [`predict`] is the other end of it — a run folder read back, and a whole
//!   picture put through the network it holds, tile by tile;
//! * [`tree`] is the other network, which answers with the curves which cut a
//!   picture into areas instead of a class for every pixel, and
//!   [`tree_training`] is the loop it is trained with;
//! * [`describe`] and [`registry`] write each network's architecture down as
//!   a versioned JSON — blocks, the shape of every tensor between them, the
//!   weights each holds — for a viewer to read, and `mauro net describe` keeps
//!   the history (`networks/`) up to date;
//! * [`blocks`] are the blocks the U-Nets here are built of, shared between
//!   them: the double convolution, and the decoder's step back up;
//! * [`overprint`] is a third: is a course printed on this map?
//! * [`terrain`] is a fourth: where is this map's terrain, without its
//!   margins, title, legend and description table? Its samples so far: the
//!   masks drawn by hand, changed together with their maps;
//! * [`photo`] is a network for another question: an aerial photo, read into
//!   the classes of a simplified map, by a U-Net on a pretrained ResNet;
//! * [`image_valid`] is that put to work while a run is still going: every
//!   epoch reads a few of the dataset's pictures back into maps and draws
//!   them beside the originals, so that a run shows its work rather than only
//!   scoring it.
//!
//! # The backend
//!
//! Picked at build time, as the device the binaries ask burn for: `flex` by
//! default, which is pure Rust and runs anywhere the renderer does and is
//! far too slow for a real run; `--features wgpu` for
//! any GPU with a Vulkan, Metal or DX12 driver; `--features cuda` for an
//! NVIDIA one. The `train` binary is built against whichever is on.

pub mod blocks;
pub mod data;
pub mod describe;
pub mod image_valid;
pub mod monitor;
pub mod overprint;
pub mod photo;
pub mod predict;
pub mod registry;
pub mod terrain;
pub mod training;
pub mod tree;
pub mod tree_training;
pub mod unet;
