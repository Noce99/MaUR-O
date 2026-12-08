//! The network: a small fully convolutional one, trained from nothing, which
//! answers with a **heat map** of "a course is here" at a sixteenth of the
//! picture's size; the map's own answer is that heat map pooled ([`pool`]).
//!
//! ```text
//! image [B, 3, H, W]
//!   stem      conv 3×3 /2, 3→24                     H/2
//!   stage1    conv 3×3 /2, 24→48, 2 residual blocks  H/4
//!   stage2    conv 3×3 /2, 48→96, 2 residual blocks  H/8
//!   stage3    conv 3×3 /2, 96→160, 2 residual blocks H/16
//!   context   2 residual blocks dilated 2 and 4      H/16
//!   head      conv 1×1, 160→1                        H/16: the heat map's logits
//! ```
//!
//! A control circle is about 30 pixels across at 150 dpi, two cells of the
//! heat map; the dilated blocks at the end let a cell see some 400 pixels
//! around it, as far as a control description table reaches.
//!
//! Nothing here is about size: a picture of any height and width divisible by
//! sixteen goes through, and the whole map is read at once.

use std::collections::BTreeMap;

use burn::config::Config;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, PaddingConfig2d, Relu};
use burn::tensor::{Device, Tensor};

use crate::net::describe::{halved, layer, NetDescriptor, Node};

/// The scope the network is registered under (see [`crate::net::registry`]).
pub const SCOPE: &str = "overprint";

/// Its name in that scope.
pub const NAME: &str = "has_course";

/// How many times the picture is halved on the way to the heat map: a cell
/// is `2^REDUCTIONS` pixels square, and a picture's sides must divide by it.
pub const REDUCTIONS: usize = 4;

/// The stem's width, then each stage's.
pub const CHANNELS: [usize; 4] = [24, 48, 96, 160];

/// How many residual blocks each stage has after its halving.
pub const BLOCKS: usize = 2;

/// The dilations of the context blocks.
pub const DILATIONS: [usize; 2] = [2, 4];

/// A 3×3 convolution with no bias (a normalization follows it), moving
/// `stride` pixels at a time and spread `dilation` apart.
fn conv3(from: usize, to: usize, stride: usize, dilation: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([from, to], [3, 3])
        .with_stride([stride, stride])
        .with_dilation([dilation, dilation])
        .with_padding(PaddingConfig2d::Explicit(
            dilation, dilation, dilation, dilation,
        ))
        .with_bias(false)
        .init(device)
}

/// Convolution, normalization, rectifier: halving the picture where its
/// stride is two.
#[derive(Module, Debug)]
pub struct ConvBlock {
    conv: Conv2d,
    norm: BatchNorm,
    relu: Relu,
}

impl ConvBlock {
    fn new(from: usize, to: usize, stride: usize, device: &Device) -> ConvBlock {
        ConvBlock {
            conv: conv3(from, to, stride, 1, device),
            norm: BatchNormConfig::new(to).init(device),
            relu: Relu::new(),
        }
    }

    fn forward_tapped(
        &self,
        x: Tensor<4>,
        path: &str,
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Tensor<4> {
        tap(&format!("{path}@in"), &x.dims());
        let x = self.conv.forward(x);
        tap(&format!("{path}/conv"), &x.dims());
        let x = self.norm.forward(x);
        tap(&format!("{path}/norm"), &x.dims());
        let x = self.relu.forward(x);
        tap(&format!("{path}/relu"), &x.dims());
        tap(path, &x.dims());
        x
    }
}

/// Two convolutions and the input added back, as a ResNet's basic block,
/// the picture's size kept.
#[derive(Module, Debug)]
pub struct ResidualBlock {
    conv1: Conv2d,
    norm1: BatchNorm,
    conv2: Conv2d,
    norm2: BatchNorm,
    relu: Relu,
}

impl ResidualBlock {
    fn new(channels: usize, dilation: usize, device: &Device) -> ResidualBlock {
        ResidualBlock {
            conv1: conv3(channels, channels, 1, dilation, device),
            norm1: BatchNormConfig::new(channels).init(device),
            conv2: conv3(channels, channels, 1, dilation, device),
            norm2: BatchNormConfig::new(channels).init(device),
            relu: Relu::new(),
        }
    }

    fn forward_tapped(
        &self,
        input: Tensor<4>,
        path: &str,
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Tensor<4> {
        tap(&format!("{path}@in"), &input.dims());
        let x = self.conv1.forward(input.clone());
        tap(&format!("{path}/conv1"), &x.dims());
        let x = self.norm1.forward(x);
        tap(&format!("{path}/norm1"), &x.dims());
        let x = self.relu.forward(x);
        tap(&format!("{path}/relu1"), &x.dims());
        let x = self.conv2.forward(x);
        tap(&format!("{path}/conv2"), &x.dims());
        let x = self.norm2.forward(x);
        tap(&format!("{path}/norm2"), &x.dims());
        let x = x + input;
        tap(&format!("{path}/add"), &x.dims());
        let x = self.relu.forward(x);
        tap(&format!("{path}/relu2"), &x.dims());
        tap(path, &x.dims());
        x
    }
}

/// A halving, then residual blocks.
#[derive(Module, Debug)]
pub struct Stage {
    down: ConvBlock,
    blocks: Vec<ResidualBlock>,
}

/// The network.
#[derive(Module, Debug)]
pub struct HasCourse {
    stem: ConvBlock,
    stages: Vec<Stage>,
    context: Vec<ResidualBlock>,
    head: Conv2d,
}

/// What a [`HasCourse`] is built as. Nothing about it varies yet; it is a
/// configuration so that a run's `training.json` can say so, and a later
/// version can add to it.
#[derive(Config, Debug)]
pub struct HasCourseConfig {
    /// The stem's width, then each stage's.
    #[config(default = "CHANNELS")]
    pub channels: [usize; 4],
    /// How many residual blocks each stage has.
    #[config(default = "BLOCKS")]
    pub blocks: usize,
}

impl Default for HasCourseConfig {
    fn default() -> HasCourseConfig {
        HasCourseConfig::new()
    }
}

impl HasCourseConfig {
    /// Builds the network on `device`, its weights at random.
    pub fn init(&self, device: &Device) -> HasCourse {
        let c = self.channels;
        let stages = (1..4)
            .map(|i| Stage {
                down: ConvBlock::new(c[i - 1], c[i], 2, device),
                blocks: (0..self.blocks)
                    .map(|_| ResidualBlock::new(c[i], 1, device))
                    .collect(),
            })
            .collect();
        HasCourse {
            stem: ConvBlock::new(3, c[0], 2, device),
            stages,
            context: DILATIONS
                .iter()
                .map(|&d| ResidualBlock::new(c[3], d, device))
                .collect(),
            head: Conv2dConfig::new([c[3], 1], [1, 1]).init(device),
        }
    }

    /// What the network is, for [`crate::net::registry`]: every block, and
    /// the shape of every tensor between them, as
    /// `HasCourse::forward_tapped` reports them.
    pub fn describe(&self) -> NetDescriptor {
        let c = self.channels;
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
        let conv_block = |id: &str, from: usize, to: usize, level: usize| -> Node {
            let (i, o) = (shape(from, level - 1), shape(to, level));
            let node = Node::new(id, "conv_block", "Conv block")
                .summary(&format!("conv 3×3 stride 2, batch norm, ReLU, {from}→{to}"))
                .child(layer::conv2d("conv", from, to, 3, false).param("stride", 2))
                .child(layer::batch_norm("norm", to))
                .child(layer::relu("relu"));
            let node = edge(node, "@in", "conv", &i);
            let node = edge(node, "conv", "norm", &o);
            let node = edge(node, "norm", "relu", &o);
            edge(node, "relu", "@out", &o)
        };
        let residual = |id: &str, channels: usize, level: usize, dilation: usize| -> Node {
            let s = shape(channels, level);
            let conv = |id: &str| {
                layer::conv2d(id, channels, channels, 3, false)
                    .param("dilation", dilation)
                    .param("padding", dilation)
            };
            let node = Node::new(id, "residual_block", "Residual block")
                .summary(&format!(
                    "2 × conv 3×3{} with batch norm, input added back",
                    if dilation > 1 {
                        format!(" dilated {dilation}")
                    } else {
                        String::new()
                    }
                ))
                .param("channels", channels)
                .param("dilation", dilation)
                .child(conv("conv1"))
                .child(layer::batch_norm("norm1", channels))
                .child(layer::relu("relu1"))
                .child(conv("conv2"))
                .child(layer::batch_norm("norm2", channels))
                .child(
                    Node::new("add", "add", "Add")
                        .summary("the block's input added back")
                        .param("inputs", 2),
                )
                .child(layer::relu("relu2"));
            let mut node = node;
            for (from, to) in [
                ("@in", "conv1"),
                ("conv1", "norm1"),
                ("norm1", "relu1"),
                ("relu1", "conv2"),
                ("conv2", "norm2"),
                ("norm2", "add:x"),
                ("@in", "add:skip"),
                ("add", "relu2"),
                ("relu2", "@out"),
            ] {
                node = edge(node, from, to, &s);
            }
            node
        };

        let mut root = Node::new(NAME, "network", "Has course")
            .summary("is a course printed on this map? a heat map at 1/16, pooled")
            .child(conv_block("stem", 3, c[0], 1));
        let mut last = "stem".to_string();
        root = edge(root, "@in", "stem", &shape(3, 0));
        for i in 1..4 {
            let id = format!("stage{i}");
            let mut stage = Node::new(&id, "stage", &format!("Stage {i}"))
                .summary(&format!(
                    "halve, then {} residual blocks, {}→{}",
                    self.blocks,
                    c[i - 1],
                    c[i]
                ))
                .child(conv_block("down", c[i - 1], c[i], i + 1));
            stage = edge(stage, "@in", "down", &shape(c[i - 1], i));
            let mut inner = "down".to_string();
            for b in 0..self.blocks {
                let block = format!("{b}");
                stage = stage.child(residual(&block, c[i], i + 1, 1));
                stage = edge(stage, &inner, &block, &shape(c[i], i + 1));
                inner = block;
            }
            stage = edge(stage, &inner, "@out", &shape(c[i], i + 1));
            root = root.child(stage);
            root = edge(root, &last, &id, &shape(c[i - 1], i));
            last = id;
        }
        let mut context = Node::new("context", "group", "Context")
            .summary("residual blocks dilated 2 and 4: a cell sees ~400 pixels around it");
        let mut inner = "@in".to_string();
        for (index, &d) in DILATIONS.iter().enumerate() {
            let id = format!("{index}");
            context = context.child(residual(&id, c[3], REDUCTIONS, d));
            context = edge(context, &inner, &id, &shape(c[3], REDUCTIONS));
            inner = id;
        }
        context = edge(context, &inner, "@out", &shape(c[3], REDUCTIONS));
        root = root
            .child(context)
            .child(layer::conv2d("head", c[3], 1, 1, true).summary("the heat map's logits"));
        root = edge(root, &last, "context", &shape(c[3], REDUCTIONS));
        root = edge(root, "context", "head", &shape(c[3], REDUCTIONS));
        root = edge(root, "head", "@out", &shape(1, REDUCTIONS));

        let mut config = BTreeMap::new();
        config.insert("channels".to_string(), serde_json::json!(c));
        config.insert("blocks".to_string(), serde_json::json!(self.blocks));
        config.insert("dilations".to_string(), serde_json::json!(DILATIONS));
        NetDescriptor::new(SCOPE, NAME, config, root)
    }
}

impl HasCourse {
    /// The heat map's logits, `[B, 1, H/16, W/16]`, of `image`, `[B, 3, H, W]`
    /// normalized by [`normalize`](super::batches::normalize).
    pub fn forward(&self, image: Tensor<4>) -> Tensor<4> {
        self.forward_tapped(image, &mut |_, _| {})
    }

    /// [`HasCourse::forward`], reporting each tensor to `tap` under the name
    /// its edge has in [`HasCourseConfig::describe`].
    pub(crate) fn forward_tapped(
        &self,
        image: Tensor<4>,
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Tensor<4> {
        tap(&format!("{NAME}@in"), &image.dims());
        let mut x = self
            .stem
            .forward_tapped(image, &format!("{NAME}/stem"), tap);
        for (i, stage) in self.stages.iter().enumerate() {
            let path = format!("{NAME}/stage{}", i + 1);
            tap(&format!("{path}@in"), &x.dims());
            x = stage.down.forward_tapped(x, &format!("{path}/down"), tap);
            for (b, block) in stage.blocks.iter().enumerate() {
                x = block.forward_tapped(x, &format!("{path}/{b}"), tap);
            }
            tap(&path, &x.dims());
        }
        tap(&format!("{NAME}/context@in"), &x.dims());
        for (index, block) in self.context.iter().enumerate() {
            x = block.forward_tapped(x, &format!("{NAME}/context/{index}"), tap);
        }
        tap(&format!("{NAME}/context"), &x.dims());
        let x = self.head.forward(x);
        tap(&format!("{NAME}/head"), &x.dims());
        x
    }
}

/// The map's logit out of its heat map's, `[B, 1, h, w]`: a soft maximum over
/// the cells `valid` (`[B, 1, h, w]`, one for a cell of the picture, nought
/// for one of padding) says are the map's,
///
/// ```text
/// m + log(mean over the valid cells of exp(r · (z − m))) / r,   m = max z
/// ```
///
/// `sharpness` (`r`) runs from a mean (near nought) to the maximum (large):
/// a course is often a few cells of a large map, so a sharp one, but a
/// network trained on the maximum alone learns from one cell a map.
/// Returns `[B]`.
pub fn pool(logits: Tensor<4>, valid: Tensor<4>, sharpness: f64) -> Tensor<1> {
    let [batch, _, h, w] = logits.dims();
    let z = logits.reshape([batch, h * w]);
    let valid = valid.reshape([batch, h * w]);
    // Padding is pushed far down before the maximum, so it is never it.
    let lifted = z.clone() + (valid.clone() - 1.0) * 1.0e4;
    let m = lifted.max_dim(1).detach();
    let count = valid.clone().sum_dim(1).clamp_min(1.0);
    let spread = ((z - m.clone()) * sharpness).clamp_max(0.0).exp() * valid;
    let mean = spread.sum_dim(1) / count;
    (m + mean.clamp_min(1.0e-30).log() / sharpness).reshape([batch])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_descriptor_matches_the_forward_pass() {
        let device = Device::flex();
        let config = HasCourseConfig::new();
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
    fn the_heat_map_is_a_sixteenth_of_the_picture() {
        let device = Device::flex();
        let net = HasCourseConfig::new().init(&device);
        let out = net.forward(Tensor::zeros([1, 3, 80, 48], &device));
        assert_eq!(out.dims(), [1, 1, 5, 3]);
    }

    #[test]
    fn pooling_leaves_the_padding_out_and_leans_to_the_maximum() {
        let device = Device::flex();
        // One map of four cells, the last padding holding a huge logit.
        let logits = Tensor::<4>::from_floats([[[[-2.0, -2.0], [4.0, 50.0]]]], &device);
        let valid = Tensor::<4>::from_floats([[[[1.0, 1.0], [1.0, 0.0]]]], &device);
        let sharp: f32 = pool(logits.clone(), valid.clone(), 50.0).into_scalar();
        assert!((sharp - 4.0).abs() < 0.05, "{sharp}");
        let soft: f32 = pool(logits, valid, 1.0e-3).into_scalar();
        assert!((soft - 0.0).abs() < 0.05, "{soft}");
    }
}
