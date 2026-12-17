//! A network which reads an aerial photo into a simplified map: for every
//! pixel, which of a few classes of ground it is — buildings, water, paved
//! ground, open land, … — or none of them.
//!
//! The other network of this crate ([`crate::net::unet`]) reads a *drawing*
//! back into the symbols it was drawn with, and is trained on drawings it
//! made itself. This one reads photos, and is trained on frames of a real
//! map laid over the photos of the same ground: a dataset of folders, each a
//! photo, the classes of its pixels and where it is (see [`data`]). A photo
//! is a harder thing to read than a drawing and a dataset of them is smaller,
//! so the network starts from an encoder which can already see: a ResNet
//! trained on ImageNet ([`resnet`]), under a U-Net decoder ([`unet`]).
//!
//! ```bash
//! # The ImageNet weights, once (timm's ResNet-34, as safetensors).
//! curl -L -o resnet34.safetensors \
//!     https://huggingface.co/timm/resnet34.a1_in1k/resolve/main/model.safetensors
//!
//! # A run, in a timestamped folder of its own under trainings/.
//! cargo run --release --features cuda -- net photo train \
//!     --backbone-weights resnet34.safetensors path/to/dataset trainings
//! ```
//!
//! The pieces, in the order they are worth reading:
//!
//! * [`data`] reads the folder: the frames, the classes, the split into a
//!   training and a validation half **by place** ([`data::split_by_place`]),
//!   the weight of each class in the loss, and what is done to a photo to
//!   make it look like another;
//! * [`osm_augment`] switches the photo or OpenStreetMap off now and then,
//!   and spoils OpenStreetMap, so that the network does not learn to copy
//!   it;
//! * [`resnet`] is the encoder and its pretrained weights;
//! * [`unet`] is the network, and how the decoder joins the encoder;
//! * [`osm`] is the network's branch for OpenStreetMap's classes, added to
//!   the photo's features at every size;
//! * [`training`] is what it is scored on — a cross-entropy weighted by
//!   class, and the intersection over union of each class — and the loop;
//! * [`predict`] reads a photo with a trained run, tile by tile, and writes
//!   what it read as a simplified map (`mauro net photo image-to-map`).

pub mod data;
pub mod osm;
pub mod osm_augment;
pub mod predict;
pub mod pyramid;
pub mod resnet;
pub mod training;
pub mod unet;
