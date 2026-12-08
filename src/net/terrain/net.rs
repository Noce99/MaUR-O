//! The network: a U-Net trained from nothing, which says for every pixel of
//! a picture of a map how likely it is to be the map's terrain.
//!
//! ```text
//! image [B, 3, H, W]
//!   encoder   5 × (double conv, max pool)    16 32 64 128 256 channels
//!   bottom    double conv                    256 channels, H/32
//!   decoder   5 × (double, join the skip, double conv)
//!   head      conv 1×1, 16→1                 H: the terrain's logits
//! ```
//!
//! Five halvings, one more than the map-reading U-Net's: whether white
//! paper is a margin or white forest is decided by what lies around it,
//! often a few centimetres of paper away, so a pixel of the bottom sees
//! some 300 pixels of a 1024-pixel picture around it. The widths stop
//! growing at [`MAX_CHANNELS`]: two classes need no more.
//!
//! A picture of any height and width divisible by `2^depth` (32) goes
//! through whole.

use std::collections::BTreeMap;

use burn::config::Config;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::tensor::{Device, Tensor};

use crate::net::blocks::{
    describe_double_conv, describe_up_block_with, DoubleConv, DoubleConvConfig, UpBlock,
    UpBlockConfig,
};
use crate::net::describe::{halved, layer, NetDescriptor, Node};

/// The scope the network is registered under (see [`crate::net::registry`]).
pub const SCOPE: &str = "terrain";

/// Its name in that scope.
pub const NAME: &str = "is_terrain";

/// How many times the encoder halves the picture.
pub const DEPTH: usize = 5;

/// The first level's width; each level below has twice its level's above.
pub const BASE_CHANNELS: usize = 16;

/// No level is wider than this.
pub const MAX_CHANNELS: usize = 256;

/// The network.
#[derive(Module, Debug)]
pub struct IsTerrain {
    down: Vec<DoubleConv>,
    pool: MaxPool2d,
    bottom: DoubleConv,
    up: Vec<UpBlock>,
    head: Conv2d,
}

/// What an [`IsTerrain`] is built as.
#[derive(Config, Debug)]
pub struct IsTerrainConfig {
    /// How many times the picture is halved.
    #[config(default = "DEPTH")]
    pub depth: usize,
    /// The first level's width.
    #[config(default = "BASE_CHANNELS")]
    pub base_channels: usize,
    /// No level is wider than this.
    #[config(default = "MAX_CHANNELS")]
    pub max_channels: usize,
}

impl Default for IsTerrainConfig {
    fn default() -> IsTerrainConfig {
        IsTerrainConfig::new()
    }
}

impl IsTerrainConfig {
    /// The width of `level`, nought the full picture's and `depth` the
    /// bottom's.
    pub fn width(&self, level: usize) -> usize {
        (self.base_channels << level).min(self.max_channels)
    }

    /// What a picture's sides must divide by.
    pub fn multiple(&self) -> usize {
        1 << self.depth
    }

    /// Builds the network on `device`, its weights at random.
    pub fn init(&self, device: &Device) -> IsTerrain {
        let mut down = Vec::with_capacity(self.depth);
        let mut from = 3;
        for level in 0..self.depth {
            down.push(DoubleConvConfig::new(from, self.width(level)).init(device));
            from = self.width(level);
        }
        let bottom = DoubleConvConfig::new(from, self.width(self.depth)).init(device);
        let up = (0..self.depth)
            .rev()
            .map(|level| {
                UpBlockConfig::new(self.width(level + 1), self.width(level))
                    .with_skip_channels(Some(self.width(level)))
                    .init(device)
            })
            .collect();
        IsTerrain {
            down,
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            bottom,
            up,
            head: Conv2dConfig::new([self.width(0), 1], [1, 1]).init(device),
        }
    }

    /// What the network is, for [`crate::net::registry`]: every block, and
    /// the shape of every tensor between them, as
    /// `IsTerrain::forward_tapped` reports them.
    pub fn describe(&self) -> NetDescriptor {
        let depth = self.depth;
        let shape = |channels: usize, level: usize| -> Vec<String> {
            vec![
                "B".to_string(),
                channels.to_string(),
                halved("H", level),
                halved("W", level),
            ]
        };
        fn edge(node: Node, from: &str, to: &str, shape: &[String]) -> Node {
            let dims: Vec<&str> = shape.iter().map(String::as_str).collect();
            node.edge(from, to, &dims)
        }

        let mut encoder = Node::new("encoder", "group", "Encoder")
            .summary(&format!(
                "{depth} × (double conv, max pool), then the bottom: what is around each pixel"
            ))
            .param("levels", depth);
        let mut from = 3;
        for level in 0..depth {
            let to = self.width(level);
            let (h, w) = (halved("H", level), halved("W", level));
            let before = if level == 0 {
                "@in".to_string()
            } else {
                format!("pool{}", level - 1)
            };
            let down = format!("down{level}");
            let pool = format!("pool{level}");
            encoder = encoder
                .child(describe_double_conv(&down, from, to, &h, &w))
                .child(layer::max_pool(&pool));
            encoder = edge(encoder, &before, &down, &shape(from, level));
            encoder = edge(encoder, &down, &pool, &shape(to, level));
            encoder = edge(
                encoder,
                &down,
                &format!("@out:skip{level}"),
                &shape(to, level),
            );
            from = to;
        }
        let bottom = self.width(depth);
        encoder = encoder.child(describe_double_conv(
            "bottom",
            from,
            bottom,
            &halved("H", depth),
            &halved("W", depth),
        ));
        encoder = edge(
            encoder,
            &format!("pool{}", depth - 1),
            "bottom",
            &shape(from, depth),
        );
        encoder = edge(encoder, "bottom", "@out", &shape(bottom, depth));

        let mut decoder = Node::new("decoder", "group", "Decoder")
            .summary(&format!(
                "{depth} × (double the picture, join a skip connection, convolve): where the \
                 border runs"
            ))
            .param("levels", depth);
        for step in 0..depth {
            let level = depth - 1 - step;
            let (h, w) = (halved("H", level), halved("W", level));
            let (hb, wb) = (halved("H", level + 1), halved("W", level + 1));
            decoder = decoder.child(describe_up_block_with(
                &format!("up{step}"),
                self.width(level + 1),
                self.width(level),
                self.width(level),
                (&h, &w),
                (&hb, &wb),
            ));
            decoder = edge(
                decoder,
                &format!("@in:skip{level}"),
                &format!("up{step}:skip"),
                &shape(self.width(level), level),
            );
        }
        decoder = edge(decoder, "@in:x", "up0:x", &shape(bottom, depth));
        for step in 0..depth - 1 {
            let level = depth - 1 - step;
            decoder = edge(
                decoder,
                &format!("up{step}"),
                &format!("up{}:x", step + 1),
                &shape(self.width(level), level),
            );
        }
        decoder = edge(
            decoder,
            &format!("up{}", depth - 1),
            "@out",
            &shape(self.width(0), 0),
        );

        let mut root = Node::new(NAME, "model", "Is terrain")
            .summary("which pixels of a picture of a map are its terrain")
            .param("depth", depth)
            .child(encoder)
            .child(decoder)
            .child(
                layer::conv2d("head", self.width(0), 1, 1, true).summary("the terrain's logits"),
            );
        root = edge(root, "@in", "encoder", &shape(3, 0));
        root = edge(root, "encoder", "decoder:x", &shape(bottom, depth));
        for level in 0..depth {
            root = edge(
                root,
                &format!("encoder:skip{level}"),
                &format!("decoder:skip{level}"),
                &shape(self.width(level), level),
            );
        }
        root = edge(root, "decoder", "head", &shape(self.width(0), 0));
        root = edge(root, "head", "@out", &shape(1, 0));

        let mut config = BTreeMap::new();
        config.insert("depth".to_string(), serde_json::json!(self.depth));
        config.insert(
            "base_channels".to_string(),
            serde_json::json!(self.base_channels),
        );
        config.insert(
            "max_channels".to_string(),
            serde_json::json!(self.max_channels),
        );
        NetDescriptor::new(SCOPE, NAME, config, root)
    }
}

impl IsTerrain {
    /// The terrain's logits, `[B, 1, H, W]`, of `image`, `[B, 3, H, W]`
    /// normalized by [`normalize`](crate::net::overprint::batches::normalize),
    /// its sides divisible by [`IsTerrainConfig::multiple`].
    pub fn forward(&self, image: Tensor<4>) -> Tensor<4> {
        self.forward_tapped(image, &mut |_, _| {})
    }

    /// [`IsTerrain::forward`], reporting each tensor to `tap` under the name
    /// its edge has in [`IsTerrainConfig::describe`].
    pub(crate) fn forward_tapped(
        &self,
        image: Tensor<4>,
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Tensor<4> {
        tap(&format!("{NAME}@in"), &image.dims());
        tap(&format!("{NAME}/encoder@in"), &image.dims());
        let mut skips = Vec::with_capacity(self.down.len());
        let mut x = image;
        for (level, block) in self.down.iter().enumerate() {
            x = block.forward_tapped(x, &format!("{NAME}/encoder/down{level}"), tap);
            tap(&format!("{NAME}/encoder:skip{level}"), &x.dims());
            skips.push(x.clone());
            x = self.pool.forward(x);
            tap(&format!("{NAME}/encoder/pool{level}"), &x.dims());
        }
        x = self
            .bottom
            .forward_tapped(x, &format!("{NAME}/encoder/bottom"), tap);
        tap(&format!("{NAME}/encoder"), &x.dims());

        tap(&format!("{NAME}/decoder@in:x"), &x.dims());
        let depth = self.up.len();
        for (step, (block, skip)) in self.up.iter().zip(skips.into_iter().rev()).enumerate() {
            tap(
                &format!("{NAME}/decoder@in:skip{}", depth - 1 - step),
                &skip.dims(),
            );
            x = block.forward_tapped(x, skip, &format!("{NAME}/decoder/up{step}"), tap);
        }
        tap(&format!("{NAME}/decoder"), &x.dims());
        let x = self.head.forward(x);
        tap(&format!("{NAME}/head"), &x.dims());
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_descriptor_matches_the_forward_pass() {
        let device = Device::flex();
        let config = IsTerrainConfig::new();
        let net = config.init(&device);
        let descriptor = config.describe();
        let mut reported = Vec::new();
        net.forward_tapped(Tensor::zeros([2, 3, 64, 96], &device), &mut |key, dims| {
            reported.push((key.to_string(), dims.to_vec()));
        });
        crate::net::describe::assert_matches_forward(
            &descriptor,
            &reported,
            &[("B", 2), ("H", 64), ("W", 96)],
        );
        assert_eq!(descriptor.total_params(), net.num_params() as u64);
        assert_eq!(descriptor.problems(), Vec::<String>::new());
    }

    #[test]
    fn the_answer_is_the_size_of_the_picture() {
        let device = Device::flex();
        let net = IsTerrainConfig::new().init(&device);
        let out = net.forward(Tensor::zeros([1, 3, 96, 64], &device));
        assert_eq!(out.dims(), [1, 1, 96, 64]);
    }

    #[test]
    fn the_widths_stop_growing() {
        let config = IsTerrainConfig::new();
        let widths: Vec<usize> = (0..=DEPTH).map(|l| config.width(l)).collect();
        assert_eq!(widths, vec![16, 32, 64, 128, 256, 256]);
        assert_eq!(config.multiple(), 32);
    }
}
