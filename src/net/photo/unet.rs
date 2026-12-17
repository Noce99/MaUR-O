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
//! # OpenStreetMap
//!
//! Built with [`PhotoUNetConfig::osm`], the network reads OpenStreetMap's
//! classes beside the photo: a light encoder of its own
//! ([`crate::net::photo::osm`]) whose features are added to the photo's
//! at each of the six sizes above — the full resolution branch, the stem,
//! the four stages, the deepest before the pyramid pooling, so that what
//! OpenStreetMap says of the whole frame reaches the pyramid too.
//!
//! ```text
//!   photo ─┬─ stem ─ stage1 ─ stage2 ─ stage3 ─ stage4
//!          │    +       +        +        +        +  ─► pyramid ─► decoder
//!   osm ───┼─ o1 ──── o2 ───── o3 ───── o4 ───── o5
//!          └─ full + o0 ─────────────────────────────────────────► up4
//! ```
//!
//! Either input may be missing from a sample ([`PhotoUNet::forward_with`]):
//! only the samples which have a photo go through the ResNet and the full
//! resolution branch, only those with OpenStreetMap through its branch, and
//! a missing input adds nothing. Each encoder's batch normalization so
//! only ever sees real inputs, and a sample without OpenStreetMap is
//! computed exactly as by the photo-only network.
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
use burn::tensor::{Device, IndexingUpdateOp, Int, Tensor, TensorData};
use serde_json::Value;

use crate::net::blocks::{
    describe_double_conv, describe_up_block_with, DoubleConv, DoubleConvConfig, UpBlock,
    UpBlockConfig,
};
use crate::net::describe::{halved, layer, NetDescriptor, Node};
use crate::net::photo::data::Inputs;
use crate::net::photo::osm::{OsmBranch, OsmBranchConfig};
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
    /// Whether the network reads OpenStreetMap's classes beside the photo
    /// (see [`crate::net::photo::osm`]).
    #[config(default = false)]
    pub osm: bool,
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

    /// The OpenStreetMap branch, its features brought to the widths of the
    /// photo's tensors: the full resolution branch, the stem, the stages.
    fn osm_config(&self) -> OsmBranchConfig {
        OsmBranchConfig::new(
            self.classes,
            [
                self.full_channels,
                STEM_CHANNELS,
                STAGE_CHANNELS[0],
                STAGE_CHANNELS[1],
                STAGE_CHANNELS[2],
                STAGE_CHANNELS[3],
            ],
        )
    }

    /// Builds the network on `device`, every weight random but the
    /// OpenStreetMap branch's projections, which start at nought.
    pub fn init(&self, device: &Device) -> PhotoUNet {
        PhotoUNet {
            osm: self.osm.then(|| self.osm_config().init(device)),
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
        let deepest = if self.pyramid {
            let (h, w) = (halved("H", REDUCTIONS), halved("W", REDUCTIONS));
            root = root.child(self.pyramid_config().describe("pyramid", &h, &w));
            "pyramid"
        } else {
            "decoder:x"
        };
        if self.osm {
            root = root.child(self.osm_config().describe("osm")).edge(
                "@in:osm",
                "osm",
                &refs(&shape(self.classes, 0)),
            );
        }
        // The photo's tensor at each size, where it goes, and its width:
        // straight there, or through a sum with OpenStreetMap's. Deepest
        // first, the order the edges of the photo-only network always had.
        let photo_tensors = [
            ("full", "add_full", "decoder:full", self.full_channels),
            ("encoder:stem", "add_stem", "decoder:skip0", STEM_CHANNELS),
            ("encoder:stage1", "add1", "decoder:skip1", STAGE_CHANNELS[0]),
            ("encoder:stage2", "add2", "decoder:skip2", STAGE_CHANNELS[1]),
            ("encoder:stage3", "add3", "decoder:skip3", STAGE_CHANNELS[2]),
            ("encoder:stage4", "add4", deepest, STAGE_CHANNELS[3]),
        ];
        for (level, &(from, add, to, channels)) in photo_tensors.iter().enumerate().rev() {
            let dims = shape(channels, level);
            root = if self.osm {
                root.child(
                    Node::new(add, "add", "Add")
                        .summary("the photo's features plus OpenStreetMap's"),
                )
                .edge(from, &format!("{add}:photo"), &refs(&dims))
                .edge(
                    &format!("osm:out{level}"),
                    &format!("{add}:osm"),
                    &refs(&dims),
                )
                .edge(add, to, &refs(&dims))
            } else {
                root.edge(from, to, &refs(&dims))
            };
            if level == REDUCTIONS && self.pyramid {
                root = root.edge("pyramid", "decoder:x", &refs(&dims));
            }
        }
        root = root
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
        // Only where it is there, so that the photo-only network's hash is
        // the one it always had.
        if self.osm {
            config.insert("osm".to_string(), Value::from(true));
        }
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
    /// The OpenStreetMap branch, where the network reads OpenStreetMap.
    osm: Option<OsmBranch>,
}

/// `x`, the tensors of the samples at `at` of a batch of `batch`, laid out
/// in the whole batch: noughts for the samples not among them.
fn spread(x: Tensor<4>, at: &Tensor<1, Int>, batch: usize) -> Tensor<4> {
    let [_, c, h, w] = x.dims();
    Tensor::zeros([batch, c, h, w], &x.device()).select_assign(
        0,
        at.clone(),
        x,
        IndexingUpdateOp::Add,
    )
}

/// `at` as a tensor of indices on `device`.
fn indices(at: &[usize], device: &Device) -> Tensor<1, Int> {
    let at: Vec<i32> = at.iter().map(|&i| i as i32).collect();
    let n = at.len();
    Tensor::from_data(TensorData::new(at, [n]), device)
}

impl PhotoUNet {
    /// `[B, classes, H, W]` of logits for a normalized photo `[B, 3, H, W]`,
    /// whose sides divide by `2^REDUCTIONS`: every sample with its photo and
    /// without OpenStreetMap.
    pub fn forward(&self, image: Tensor<4>) -> Tensor<4> {
        let batch = image.dims()[0];
        self.forward_with(image, None, &vec![Inputs::Photo; batch])
    }

    /// `[B, classes, H, W]` of logits for samples with the inputs `inputs`
    /// says (one each): the photo `[B, 3, H, W]` (whatever is there for a
    /// sample without one, which is not read) and OpenStreetMap's one-hot
    /// `[B, classes, H, W]` (likewise), `None` where no sample has it.
    ///
    /// OpenStreetMap is left unread by a network without its branch.
    /// Panics where a sample has neither input.
    pub fn forward_with(
        &self,
        image: Tensor<4>,
        osm: Option<Tensor<4>>,
        inputs: &[Inputs],
    ) -> Tensor<4> {
        self.forward_tapped(image, osm, inputs, &mut |_, _| {})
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

    /// Whether it reads OpenStreetMap.
    pub fn reads_osm(&self) -> bool {
        self.osm.is_some()
    }

    /// This network with the OpenStreetMap branch `config` asks for: its
    /// own where it has one and `config` wants one, a new one (which
    /// changes nothing it answers, see [`crate::net::photo::osm`]) where it
    /// has none, none where `config` wants none. What a warm start from
    /// another run is built with.
    pub fn with_osm_branch(mut self, config: &PhotoUNetConfig, device: &Device) -> PhotoUNet {
        self.osm = if config.osm {
            Some(
                self.osm
                    .take()
                    .unwrap_or_else(|| config.osm_config().init(device)),
            )
        } else {
            None
        };
        self
    }

    /// The encoder alone: what a learning rate of its own is set for.
    pub fn encoder(&self) -> &ResNet {
        &self.encoder
    }

    /// The photo's tensors at each size, full size first — the full
    /// resolution branch, the stem, the four stages — for the samples at
    /// `at` alone, laid out in the whole batch of `batch`.
    fn photo_features(
        &self,
        image: Tensor<4>,
        at: &[usize],
        batch: usize,
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Vec<Tensor<4>> {
        let device = image.device();
        let index = (at.len() < batch).then(|| indices(at, &device));
        let image = match &index {
            Some(index) => image.select(0, index.clone()),
            None => image,
        };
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
        let mut out = vec![full, features.stem];
        out.extend(features.stages);
        match &index {
            Some(index) => out.into_iter().map(|x| spread(x, index, batch)).collect(),
            None => out,
        }
    }

    /// [`PhotoUNet::forward_with`], reporting every tensor's shape to `tap`
    /// under the name [`PhotoUNetConfig::describe`] gives it.
    pub(crate) fn forward_tapped(
        &self,
        image: Tensor<4>,
        osm: Option<Tensor<4>>,
        inputs: &[Inputs],
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Tensor<4> {
        let batch = image.dims()[0];
        assert_eq!(inputs.len(), batch, "the inputs of every sample");
        let device = image.device();
        let with_photo: Vec<usize> = (0..batch).filter(|&i| inputs[i].photo()).collect();
        let (branch, osm, with_osm) = match (&self.osm, osm) {
            (Some(branch), Some(osm)) => {
                let at: Vec<usize> = (0..batch).filter(|&i| inputs[i].osm()).collect();
                (Some(branch), Some(osm), at)
            }
            _ => (None, None, Vec::new()),
        };
        assert!(
            (0..batch).all(|i| with_photo.contains(&i) || with_osm.contains(&i)),
            "a sample has neither input"
        );

        tap("photo_unet@in", &image.dims());
        let photo =
            (!with_photo.is_empty()).then(|| self.photo_features(image, &with_photo, batch, tap));
        let from_osm = match (branch, osm) {
            (Some(branch), Some(osm)) if !with_osm.is_empty() => {
                tap("photo_unet@in:osm", &osm.dims());
                let index = (with_osm.len() < batch).then(|| indices(&with_osm, &device));
                let osm = match &index {
                    Some(index) => osm.select(0, index.clone()),
                    None => osm,
                };
                let out = branch.forward_tapped(osm, "photo_unet/osm", tap);
                for (level, tensor) in out.iter().enumerate() {
                    tap(&format!("photo_unet/osm:out{level}"), &tensor.dims());
                }
                Some((out, index))
            }
            _ => None,
        };
        let adds = ["add_full", "add_stem", "add1", "add2", "add3", "add4"];
        let tensors: Vec<Tensor<4>> = match (photo, from_osm) {
            (Some(photo), None) => photo,
            (None, Some((osm, index))) => match index {
                Some(index) => osm.into_iter().map(|x| spread(x, &index, batch)).collect(),
                None => osm,
            },
            (Some(photo), Some((osm, index))) => photo
                .into_iter()
                .zip(osm)
                .zip(adds)
                .map(|((photo, osm), add)| {
                    let sum = match &index {
                        Some(index) => {
                            photo.select_assign(0, index.clone(), osm, IndexingUpdateOp::Add)
                        }
                        None => photo + osm,
                    };
                    tap(&format!("photo_unet/{add}"), &sum.dims());
                    sum
                })
                .collect(),
            (None, None) => unreachable!("every sample has an input"),
        };

        let [full, stem, stage1, stage2, stage3, stage4]: [Tensor<4>; 6] = tensors
            .try_into()
            .unwrap_or_else(|_| unreachable!("six sizes"));
        let skips = [
            ("skip3", stage3),
            ("skip2", stage2),
            ("skip1", stage1),
            ("skip0", stem),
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
            (Backbone::ResNet18, DECODER_CHANNELS, true, false),
            (Backbone::ResNet34, DECODER_CHANNELS, true, false),
            (Backbone::ResNet18, FIRST_DECODER_CHANNELS, false, false),
            (Backbone::ResNet34, DECODER_CHANNELS, true, true),
            (Backbone::ResNet18, FIRST_DECODER_CHANNELS, false, true),
        ];
        for (backbone, decoder_channels, pyramid, osm) in shapes {
            let config = PhotoUNetConfig::new(6)
                .with_backbone(backbone)
                .with_decoder_channels(decoder_channels)
                .with_pyramid(pyramid)
                .with_osm(osm)
                .with_full_channels(decoder_channels[4]);
            let net = config.init(&device);
            let descriptor = config.describe();

            let mut reported = Vec::new();
            net.forward_tapped(
                Tensor::zeros([2, 3, 64, 96], &device),
                osm.then(|| Tensor::zeros([2, 6, 64, 96], &device)),
                &[Inputs::Both; 2],
                &mut |key, dims| {
                    reported.push((key.to_string(), dims.to_vec()));
                },
            );
            crate::net::describe::assert_matches_forward(
                &descriptor,
                &reported,
                &[("B", 2), ("H", 64), ("W", 96)],
            );
            assert_eq!(descriptor.total_params(), net.num_params() as u64);
            assert_eq!(descriptor.problems(), Vec::<String>::new());
        }
    }

    /// A photo of noise and a one-hot of OpenStreetMap of noise, `[b, …]`.
    fn noise(b: usize, classes: usize, side: usize, device: &Device) -> (Tensor<4>, Tensor<4>) {
        let image = Tensor::random(
            [b, 3, side, side],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            device,
        );
        let class = Tensor::<4>::random(
            [b, 1, side, side],
            burn::tensor::Distribution::Uniform(0.0, classes as f64),
            device,
        )
        .floor();
        let channels: Tensor<4> = Tensor::<1, Int>::arange(0..classes as i64, device)
            .float()
            .reshape([1, classes, 1, 1]);
        let osm = class.equal(channels).float();
        (image, osm)
    }

    fn largest_difference(a: Tensor<4>, b: Tensor<4>) -> f32 {
        (a - b).abs().max().into_scalar()
    }

    /// With its projections at nought, as it is built, a network with the
    /// OpenStreetMap branch answers exactly what the same network without
    /// it does, OpenStreetMap or not: what a warm start relies on.
    #[test]
    fn a_new_branch_changes_nothing() {
        let device = Device::flex();
        let net = PhotoUNetConfig::new(4)
            .with_backbone(Backbone::ResNet18)
            .with_osm(true)
            .init(&device);
        let (image, osm) = noise(2, 4, 64, &device);
        let with = net.forward_with(image.clone(), Some(osm), &[Inputs::Both; 2]);
        let photo_only = PhotoUNet { osm: None, ..net };
        let without = photo_only.forward(image);
        assert_eq!(largest_difference(with, without), 0.0);
    }

    /// A sample's answer does not depend on what the other samples of its
    /// batch have of the two inputs (outside training, where the batch
    /// normalization keeps to its running statistics): the selecting and
    /// spreading back put every sample where it was. A batch with no photo
    /// at all runs too.
    #[test]
    fn a_sample_is_read_the_same_in_any_batch() {
        let device = Device::flex();
        let mut net = PhotoUNetConfig::new(4)
            .with_backbone(Backbone::ResNet18)
            .with_osm(true)
            .init(&device);
        net.osm = net
            .osm
            .map(|branch| branch.with_random_projections(&device));
        let (image, osm) = noise(3, 4, 64, &device);
        let inputs = [Inputs::Both, Inputs::Photo, Inputs::Osm];
        let together = net.forward_with(image.clone(), Some(osm.clone()), &inputs);
        for (i, &own) in inputs.iter().enumerate() {
            let alone = net.forward_with(
                image.clone().slice(i..i + 1),
                Some(osm.clone().slice(i..i + 1)),
                &[own],
            );
            let difference = largest_difference(together.clone().slice(i..i + 1), alone);
            assert!(difference < 1e-4, "sample {i} ({own:?}): {difference}");
        }
        // OpenStreetMap changes the answer of a sample which has it.
        let both = net.forward_with(
            image.clone().slice(0..1),
            Some(osm.clone().slice(0..1)),
            &[Inputs::Both],
        );
        let photo = net.forward_with(image.clone().slice(0..1), None, &[Inputs::Photo]);
        assert!(largest_difference(both, photo) > 1e-3);
        // Every photo off.
        let logits = net.forward_with(image, Some(osm), &[Inputs::Osm; 3]);
        assert_eq!(logits.dims(), [3, 4, 64, 64]);
    }
}
