//! The photo network: a U-Net whose encoder is a pretrained ResNet.
//!
//! The shape is the one segmentation networks on aerial photos have mostly
//! settled on: the encoder is [`crate::net::photo::resnet`], which arrives
//! knowing what edges and textures are, and the decoder is the U-Net's own
//! ([`crate::net::blocks::UpBlock`]), doubling the picture back up one stage
//! at a time and joining at each the stage of the encoder which saw it at
//! that size.
//!
//! A ResNet halves the picture twice before its first stage, so the finest
//! thing its stages see is a quarter of the photo; the stem's own output, at
//! a half, is the finest it has at all. At half a metre a pixel a footpath
//! or a stream is two to six pixels wide, which is about what a quarter
//! resolution loses. So beside the encoder there is a small **full
//! resolution branch** — one double convolution on the photo itself, of
//! [`PhotoUNetConfig::full_channels`] channels — which the last step of the
//! decoder joins as its skip connection, the way the stem's output is joined
//! by the step before it.
//!
//! Between the encoder's deepest stage and the decoder sits a **pyramid
//! pooling** block ([`crate::net::photo::pyramid`]), which lays what the
//! whole frame, its halves, thirds and sixths look like beside every pixel
//! of the stage: the classes hardest to tell apart (open land and private
//! ground, kinds of vegetation) are told apart by their surroundings.
//!
//! ```text
//!   photo ─┬─ stem (H/2) ─ stage1 (H/4) ─ stage2 (H/8) ─ stage3 (H/16) ─ stage4 (H/32)
//!          │     │            │             │              │               │
//!          │     │            │             │              │            pyramid
//!          │     │            │             │              └── up0 ◄───────┘
//!          │     │            │             └───────────────── up1
//!          │     │            └─────────────────────────────── up2
//!          │     └──────────────────────────────────────────── up3
//!          └── full (H) ──────────────────────────────────────  up4 ─ head ─ classes
//! ```
//!
//! # What comes out
//!
//! [`PhotoUNet::forward`] is `[B, classes, H, W]` of logits, one per class
//! of the dataset's `classes.json`, the background (index 0, "none of the
//! classes") among them. A softmax over them is the network's answer; the
//! loss and the metrics are in [`crate::net::photo::training`].
//!
//! The photo goes in normalized as ImageNet's were (see
//! [`crate::net::photo::data::normalize`]), and its sides must divide by
//! `2^`[`REDUCTIONS`].

use std::collections::BTreeMap;
use std::path::Path;

use burn::config::Config;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::tensor::activation::softmax;
use burn::tensor::{Device, Tensor};
use serde_json::Value;

use crate::net::blocks::{
    describe_double_conv, describe_up_block_with, DoubleConv, DoubleConvConfig, UpBlock,
    UpBlockConfig,
};
use crate::net::describe::{halved, layer, NetDescriptor, Node};
use crate::net::photo::pyramid::{PyramidPooling, PyramidPoolingConfig};
use crate::net::photo::resnet::{
    self, load_pretrained, Backbone, ResNet, ResNetConfig, REDUCTIONS, STAGE_CHANNELS,
    STEM_CHANNELS,
};

/// The widths of the decoder's five steps, deepest first: from the bottom
/// (a thirty-second of the photo) to full size. Halving at every step, as
/// the encoder doubles, and down to thirty-two at full size, where there
/// are the most pixels and least is left to decide.
pub const DECODER_CHANNELS: [usize; 5] = [512, 256, 128, 64, 32];

/// The widths the decoder had before they were doubled, and no pyramid
/// pooling: what a run whose `training.json` names neither was built as.
pub const FIRST_DECODER_CHANNELS: [usize; 5] = [256, 128, 64, 32, 16];

/// The default width of the full resolution branch: as wide as the last
/// step of the decoder, which is what [`UpBlock`] joins it to.
pub const DEFAULT_FULL_CHANNELS: usize = 32;

/// The scope the network is registered under (see [`crate::net::registry`]).
pub const SCOPE: &str = "photo_to_map";

/// Its name in that scope.
pub const NAME: &str = "resnet_unet";

/// What a [`PhotoUNet`] is to be built as.
#[derive(Config, Debug)]
pub struct PhotoUNetConfig {
    /// How many classes the network answers with: the dataset's classes and
    /// the background.
    pub classes: usize,
    /// Which ResNet the encoder is.
    #[config(default = "Backbone::ResNet34")]
    pub backbone: Backbone,
    /// The width of the full resolution branch.
    #[config(default = "DEFAULT_FULL_CHANNELS")]
    pub full_channels: usize,
    /// The widths of the decoder's five steps, deepest first.
    #[config(default = "DECODER_CHANNELS")]
    pub decoder_channels: [usize; 5],
    /// Whether pyramid pooling sits between the encoder and the decoder.
    #[config(default = true)]
    pub pyramid: bool,
}

impl PhotoUNetConfig {
    /// The width of the decoder's last step, which the head reads.
    fn last_channels(&self) -> usize {
        self.decoder_channels[4]
    }

    /// The pyramid pooling on the encoder's deepest stage.
    fn pyramid_config(&self) -> PyramidPoolingConfig {
        PyramidPoolingConfig::new(STAGE_CHANNELS[3])
    }

    /// What each step of the decoder takes from below, joins, and makes:
    /// `(in, skip, out)`, deepest first.
    fn steps(&self) -> [(usize, usize, usize); 5] {
        let skips = [
            STAGE_CHANNELS[2],
            STAGE_CHANNELS[1],
            STAGE_CHANNELS[0],
            STEM_CHANNELS,
            self.full_channels,
        ];
        let mut from = STAGE_CHANNELS[3];
        let mut steps = [(0, 0, 0); 5];
        for (step, (&skip, &to)) in skips.iter().zip(self.decoder_channels.iter()).enumerate() {
            steps[step] = (from, skip, to);
            from = to;
        }
        steps
    }

    /// Builds the network on `device`, every weight random.
    pub fn init(&self, device: &Device) -> PhotoUNet {
        PhotoUNet {
            encoder: ResNetConfig::new(self.backbone).init(device),
            pyramid: self.pyramid.then(|| self.pyramid_config().init(device)),
            full: DoubleConvConfig::new(3, self.full_channels).init(device),
            up: self
                .steps()
                .iter()
                .map(|&(from, skip, to)| {
                    UpBlockConfig::new(from, to)
                        .with_skip_channels(Some(skip))
                        .init(device)
                })
                .collect(),
            head: Conv2dConfig::new([self.last_channels(), self.classes], [1, 1]).init(device),
            classes: self.classes,
        }
    }

    /// Builds the network on `device` with the encoder's weights read out of
    /// `weights` — see [`load_pretrained`] — and the rest random.
    pub fn init_pretrained(&self, weights: &Path, device: &Device) -> Result<PhotoUNet, String> {
        let mut net = self.init(device);
        net.encoder = load_pretrained(net.encoder, weights)?;
        Ok(net)
    }

    /// What this network is, as [`crate::net::describe`] writes it down;
    /// held to the forward pass by a test.
    pub fn describe(&self) -> NetDescriptor {
        let shape = |channels: usize, level: usize| -> [String; 4] {
            [
                "B".to_string(),
                channels.to_string(),
                halved("H", level),
                halved("W", level),
            ]
        };
        fn refs(dims: &[String; 4]) -> [&str; 4] {
            [&dims[0], &dims[1], &dims[2], &dims[3]]
        }

        // Step `step` of the decoder makes the picture at this many halvings.
        let level = |step: usize| REDUCTIONS - 1 - step;
        let skip_ports = ["skip3", "skip2", "skip1", "skip0", "full"];
        let mut decoder = Node::new("decoder", "group", "Decoder")
            .summary("5 × (double the picture, join the encoder's stage at that size, convolve)")
            .param("levels", REDUCTIONS);
        for (step, &(from, skip, to)) in self.steps().iter().enumerate() {
            let (h, w) = (halved("H", level(step)), halved("W", level(step)));
            let (hb, wb) = (halved("H", level(step) + 1), halved("W", level(step) + 1));
            decoder = decoder
                .child(describe_up_block_with(
                    &format!("up{step}"),
                    from,
                    skip,
                    to,
                    (&h, &w),
                    (&hb, &wb),
                ))
                .edge(
                    &format!("@in:{}", skip_ports[step]),
                    &format!("up{step}:skip"),
                    &refs(&shape(skip, level(step))),
                );
            decoder = if step == 0 {
                decoder.edge("@in:x", "up0:x", &refs(&shape(from, REDUCTIONS)))
            } else {
                decoder.edge(
                    &format!("up{}", step - 1),
                    &format!("up{step}:x"),
                    &refs(&shape(from, level(step) + 1)),
                )
            };
        }
        decoder = decoder.edge("up4", "@out", &refs(&shape(self.last_channels(), 0)));

        let mut root = Node::new("photo_unet", "model", "ResNet U-Net")
            .summary("reads an aerial photo, pixel by pixel, into the classes of a simplified map")
            .child(resnet::describe(self.backbone, "encoder"))
            .child(
                describe_double_conv("full", 3, self.full_channels, "H", "W")
                    .summary("the full resolution branch: what the encoder's stem halves away"),
            )
            .child(decoder)
            .child(
                layer::conv2d("head", self.last_channels(), self.classes, 1, true).summary(
                    &format!("{} class logits, the background's first", self.classes),
                ),
            )
            .edge("@in", "encoder", &refs(&shape(3, 0)))
            .edge("@in", "full", &refs(&shape(3, 0)));
        let deepest_shape = shape(STAGE_CHANNELS[3], REDUCTIONS);
        let deepest = refs(&deepest_shape);
        root = if self.pyramid {
            let (h, w) = (halved("H", REDUCTIONS), halved("W", REDUCTIONS));
            root.child(self.pyramid_config().describe("pyramid", &h, &w))
                .edge("encoder:stage4", "pyramid", &deepest)
                .edge("pyramid", "decoder:x", &deepest)
        } else {
            root.edge("encoder:stage4", "decoder:x", &deepest)
        };
        for (stage, port) in [(3usize, "skip3"), (2, "skip2"), (1, "skip1")] {
            root = root.edge(
                &format!("encoder:stage{stage}"),
                &format!("decoder:{port}"),
                &refs(&shape(STAGE_CHANNELS[stage - 1], stage + 1)),
            );
        }
        root = root
            .edge(
                "encoder:stem",
                "decoder:skip0",
                &refs(&shape(STEM_CHANNELS, 1)),
            )
            .edge("full", "decoder:full", &refs(&shape(self.full_channels, 0)))
            .edge("decoder", "head", &refs(&shape(self.last_channels(), 0)))
            .edge("head", "@out", &refs(&shape(self.classes, 0)));

        let mut config = BTreeMap::new();
        config.insert("classes".to_string(), Value::from(self.classes));
        config.insert("backbone".to_string(), Value::from(self.backbone.name()));
        config.insert("full_channels".to_string(), Value::from(self.full_channels));
        config.insert(
            "decoder_channels".to_string(),
            Value::from(self.decoder_channels.to_vec()),
        );
        config.insert("pyramid".to_string(), Value::from(self.pyramid));
        NetDescriptor::new(SCOPE, NAME, config, root)
    }
}

/// A U-Net on a ResNet, which reads an aerial photo into map classes.
#[derive(Module, Debug)]
pub struct PhotoUNet {
    /// The pretrained encoder.
    pub(crate) encoder: ResNet,
    /// The pyramid pooling on its deepest stage, where there is one.
    pyramid: Option<PyramidPooling>,
    /// The full resolution branch.
    full: DoubleConv,
    /// The decoder, deepest first.
    up: Vec<UpBlock>,
    /// The 1×1 convolution which turns features into class logits.
    head: Conv2d,
    /// How many classes it answers with.
    classes: usize,
}

impl PhotoUNet {
    /// `[B, classes, H, W]` of logits for a normalized photo `[B, 3, H, W]`,
    /// whose sides divide by `2^REDUCTIONS`.
    pub fn forward(&self, image: Tensor<4>) -> Tensor<4> {
        self.forward_tapped(image, &mut |_, _| {})
    }

    /// The softmax of [`PhotoUNet::forward`]: the probability of each class
    /// at each pixel.
    pub fn predict(&self, image: Tensor<4>) -> Tensor<4> {
        softmax(self.forward(image), 1)
    }

    /// How many classes it answers with, the background's included.
    pub fn classes(&self) -> usize {
        self.classes
    }

    /// The encoder alone: what a learning rate of its own is set for.
    pub fn encoder(&self) -> &ResNet {
        &self.encoder
    }

    /// [`PhotoUNet::forward`], reporting every tensor's shape to `tap` under
    /// the name [`PhotoUNetConfig::describe`] gives it.
    pub(crate) fn forward_tapped(
        &self,
        image: Tensor<4>,
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Tensor<4> {
        tap("photo_unet@in", &image.dims());
        let full = self
            .full
            .forward_tapped(image.clone(), "photo_unet/full", tap);
        let features = self
            .encoder
            .forward_tapped(image, "photo_unet/encoder", tap);
        tap("photo_unet/encoder:stem", &features.stem.dims());
        for (stage, tensor) in features.stages.iter().enumerate() {
            tap(
                &format!("photo_unet/encoder:stage{}", stage + 1),
                &tensor.dims(),
            );
        }

        let [stage1, stage2, stage3, stage4] = features.stages;
        let skips = [
            ("skip3", stage3),
            ("skip2", stage2),
            ("skip1", stage1),
            ("skip0", features.stem),
            ("full", full),
        ];
        let stage4 = match &self.pyramid {
            Some(pyramid) => pyramid.forward_tapped(stage4, "photo_unet/pyramid", tap),
            None => stage4,
        };
        tap("photo_unet/decoder@in:x", &stage4.dims());
        let mut x = stage4;
        for (step, (block, (port, skip))) in self.up.iter().zip(skips).enumerate() {
            tap(&format!("photo_unet/decoder@in:{port}"), &skip.dims());
            x = block.forward_tapped(x, skip, &format!("photo_unet/decoder/up{step}"), tap);
        }
        tap("photo_unet/decoder", &x.dims());
        let x = self.head.forward(x);
        tap("photo_unet/head", &x.dims());
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_answer_is_a_logit_per_class_at_every_pixel() {
        let device = Device::flex();
        let net = PhotoUNetConfig::new(6)
            .with_backbone(Backbone::ResNet18)
            .init(&device);
        let logits = net.forward(Tensor::zeros([2, 3, 64, 96], &device));
        assert_eq!(logits.dims(), [2, 6, 64, 96]);
        let probabilities = net.predict(Tensor::zeros([1, 3, 32, 32], &device));
        let total: f32 = probabilities.sum().into_scalar();
        assert!((total - 32.0 * 32.0).abs() < 1.0, "{total}");
    }

    /// The descriptor says what the forward pass does, edge for edge, and
    /// counts the weights the module has.
    #[test]
    fn the_descriptor_matches_the_forward_pass() {
        let device = Device::flex();
        let shapes = [
            (Backbone::ResNet18, DECODER_CHANNELS, true),
            (Backbone::ResNet34, DECODER_CHANNELS, true),
            (Backbone::ResNet18, FIRST_DECODER_CHANNELS, false),
        ];
        for (backbone, decoder_channels, pyramid) in shapes {
            let config = PhotoUNetConfig::new(6)
                .with_backbone(backbone)
                .with_decoder_channels(decoder_channels)
                .with_pyramid(pyramid)
                .with_full_channels(decoder_channels[4]);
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
    }
}
