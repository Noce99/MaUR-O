//! A ResNet: the encoder of the photo network, and the half of it which
//! arrives already trained.
//!
//! A photo is not a drawing. Its colours wander with the season, the sun
//! and the camera; a roof is a texture before it is a colour; and the few
//! thousand frames of a dataset are nowhere near enough to learn what an
//! edge, a texture and a shadow are from nothing. A ResNet trained on
//! ImageNet has learned that already, so the encoder here is one, built
//! layer for layer as torchvision builds it ("Deep Residual Learning for
//! Image Recognition", He et al., 2015) and loaded from its published weights
//! ([`load_pretrained`]).
//!
//! Only the convolutional part: the stem (a 7×7 convolution which halves
//! the picture, and a max pool which halves it again) and four stages of
//! residual blocks, the last three each halving it once more. The classifier
//! at the end of an ImageNet ResNet — a global average and a dense layer to a
//! thousand classes — answers a question this network never asks, so it is
//! not built, and its weights in the file are left unread.
//!
//! [`ResNet::forward`] gives back what each stage saw ([`Features`]), since
//! a U-Net's decoder wants all of them: the stem's at half the picture and
//! each stage's at a quarter, an eighth, a sixteenth and a thirty-second.
//!
//! # The two depths
//!
//! [`Backbone::ResNet34`] (3, 4, 6 and 3 blocks a stage, 21 million values)
//! is the default; [`Backbone::ResNet18`] (2 of each, 11 million) is the
//! lighter one, for a smaller card or a quicker first run. Both are made of
//! basic blocks — two 3×3 convolutions and a shortcut — and have the same
//! widths, 64, 128, 256 and 512, so the decoder on them is the same. The
//! deeper ResNets (50 and up) are made of another block, with four times the
//! channels out of each stage, and would want a decoder of their own.
//!
//! # The names
//!
//! The modules are named as torchvision names them (`conv1`, `bn1`,
//! `layer1`, …, `downsample`) so that the weights load by name. The one
//! difference is the shortcut's: torchvision's is a `Sequential`, whose
//! parts are `downsample.0` and `downsample.1`, and here it is a module with
//! a `conv` and a `bn` — [`load_pretrained`] renames the one into the other.

use std::path::Path;

use burn::config::Config;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, PaddingConfig2d, Relu};
use burn::store::{ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore};
use burn::tensor::{Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::net::describe::{halved, layer, Node};

/// Which ResNet the encoder is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backbone {
    /// ResNet-18: two basic blocks in each of the four stages.
    ResNet18,
    /// ResNet-34: three, four, six and three.
    ResNet34,
}

impl Backbone {
    /// How many basic blocks each of the four stages has.
    pub fn blocks(self) -> [usize; 4] {
        match self {
            Backbone::ResNet18 => [2, 2, 2, 2],
            Backbone::ResNet34 => [3, 4, 6, 3],
        }
    }

    /// Its name as the command line and a run's `training.json` write it.
    pub fn name(self) -> &'static str {
        match self {
            Backbone::ResNet18 => "resnet18",
            Backbone::ResNet34 => "resnet34",
        }
    }
}

/// How many channels the stem makes, and each stage after it.
pub const STEM_CHANNELS: usize = 64;

/// The widths of the four stages.
pub const STAGE_CHANNELS: [usize; 4] = [64, 128, 256, 512];

/// How many times the encoder halves the picture by its last stage: the
/// stem twice, then the three stages after the first once each. A picture's
/// sides have to divide by `2^REDUCTIONS` for the decoder to put it back
/// together.
pub const REDUCTIONS: usize = 5;

/// The mean of ImageNet's pictures, red, green and blue, on `[0, 1]`: what
/// the encoder's weights were trained to have subtracted from each pixel.
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];

/// Their standard deviation, which each pixel was then divided by.
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// What a [`ResNet`] is to be built as.
#[derive(Config, Debug)]
pub struct ResNetConfig {
    /// Which of the two.
    pub backbone: Backbone,
}

impl ResNetConfig {
    /// Builds the encoder on `device`, with random weights.
    pub fn init(&self, device: &Device) -> ResNet {
        let mut from = STEM_CHANNELS;
        let mut stages = Vec::with_capacity(4);
        for (stage, (&count, &width)) in self
            .backbone
            .blocks()
            .iter()
            .zip(STAGE_CHANNELS.iter())
            .enumerate()
        {
            // The first stage works at the stem's size; each one after it
            // halves the picture in its first block.
            let stride = if stage == 0 { 1 } else { 2 };
            let blocks = (0..count)
                .map(|index| {
                    let (in_channels, stride) = if index == 0 {
                        (from, stride)
                    } else {
                        (width, 1)
                    };
                    basic_block(in_channels, width, stride, device)
                })
                .collect();
            stages.push(blocks);
            from = width;
        }
        let [layer1, layer2, layer3, layer4]: [Vec<BasicBlock>; 4] =
            stages.try_into().expect("four stages");
        ResNet {
            conv1: conv(3, STEM_CHANNELS, 7, 2, device),
            bn1: BatchNormConfig::new(STEM_CHANNELS).init(device),
            relu: Relu::new(),
            maxpool: MaxPool2dConfig::new([3, 3])
                .with_strides([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(),
            layer1,
            layer2,
            layer3,
            layer4,
        }
    }
}

/// A `kernel` by `kernel` convolution from `from` to `to` channels, moving
/// `stride` pixels at a time and padded to keep the picture the size it was
/// (divided by the stride). No bias: a batch normalization follows every one.
fn conv(from: usize, to: usize, kernel: usize, stride: usize, device: &Device) -> Conv2d {
    let pad = kernel / 2;
    Conv2dConfig::new([from, to], [kernel, kernel])
        .with_stride([stride, stride])
        .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
        .with_bias(false)
        .init(device)
}

/// A basic block from `from` channels to `to`, halving the picture where
/// `stride` is two.
fn basic_block(from: usize, to: usize, stride: usize, device: &Device) -> BasicBlock {
    BasicBlock {
        conv1: conv(from, to, 3, stride, device),
        bn1: BatchNormConfig::new(to).init(device),
        relu: Relu::new(),
        conv2: conv(to, to, 3, 1, device),
        bn2: BatchNormConfig::new(to).init(device),
        // A shortcut has to be the shape of what it is added to: where the
        // block changes the width or the size, a 1×1 convolution makes it so.
        downsample: (from != to || stride != 1).then(|| Downsample {
            conv: conv(from, to, 1, stride, device),
            bn: BatchNormConfig::new(to).init(device),
        }),
    }
}

/// The encoder: a ResNet without its classifier.
#[derive(Module, Debug)]
pub struct ResNet {
    /// The stem's 7×7 convolution, which halves the picture.
    conv1: Conv2d,
    /// Its normalization.
    bn1: BatchNorm,
    /// The rectifier, which holds nothing and serves everywhere.
    relu: Relu,
    /// The stem's max pool, which halves the picture again.
    maxpool: MaxPool2d,
    /// The four stages.
    layer1: Vec<BasicBlock>,
    /// The second stage, halving the picture in its first block.
    layer2: Vec<BasicBlock>,
    /// The third.
    layer3: Vec<BasicBlock>,
    /// The fourth.
    layer4: Vec<BasicBlock>,
}

/// Two 3×3 convolutions and a shortcut around them.
#[derive(Module, Debug)]
pub struct BasicBlock {
    conv1: Conv2d,
    bn1: BatchNorm,
    relu: Relu,
    conv2: Conv2d,
    bn2: BatchNorm,
    /// What makes the shortcut the shape of the block's answer, where the
    /// two differ.
    downsample: Option<Downsample>,
}

/// A shortcut which changes width or size: a 1×1 convolution and its
/// normalization.
#[derive(Module, Debug)]
pub struct Downsample {
    conv: Conv2d,
    bn: BatchNorm,
}

/// What each part of the encoder saw, finest first.
pub struct Features {
    /// The stem's, before its max pool: `[B, 64, H/2, W/2]`.
    pub stem: Tensor<4>,
    /// The four stages': `[B, 64, H/4, W/4]`, `[B, 128, H/8, W/8]`,
    /// `[B, 256, H/16, W/16]` and `[B, 512, H/32, W/32]`.
    pub stages: [Tensor<4>; 4],
}

impl ResNet {
    /// What each part of the encoder makes of `image`, `[B, 3, H, W]`
    /// normalized as ImageNet's were ([`IMAGENET_MEAN`], [`IMAGENET_STD`]).
    pub fn forward(&self, image: Tensor<4>) -> Features {
        self.forward_tapped(image, "", &mut |_, _| {})
    }

    /// [`ResNet::forward`], reporting each tensor to `tap` under `path` as
    /// [`describe`] names it.
    pub(crate) fn forward_tapped(
        &self,
        image: Tensor<4>,
        path: &str,
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Features {
        tap(&format!("{path}@in"), &image.dims());
        let x = self.conv1.forward(image);
        tap(&format!("{path}/conv1"), &x.dims());
        let x = self.bn1.forward(x);
        tap(&format!("{path}/bn1"), &x.dims());
        let stem = self.relu.forward(x);
        tap(&format!("{path}/relu"), &stem.dims());
        let x = self.maxpool.forward(stem.clone());
        tap(&format!("{path}/maxpool"), &x.dims());

        let mut x = x;
        let mut stages = Vec::with_capacity(4);
        for (index, stage) in [&self.layer1, &self.layer2, &self.layer3, &self.layer4]
            .into_iter()
            .enumerate()
        {
            let stage_path = format!("{path}/layer{}", index + 1);
            tap(&format!("{stage_path}@in"), &x.dims());
            for (number, block) in stage.iter().enumerate() {
                x = block.forward_tapped(x, &format!("{stage_path}/{number}"), tap);
            }
            tap(&stage_path, &x.dims());
            stages.push(x.clone());
        }
        let stages: [Tensor<4>; 4] = stages.try_into().expect("four stages");
        Features { stem, stages }
    }
}

impl BasicBlock {
    /// The block, reporting each tensor to `tap` under `path`.
    fn forward_tapped(
        &self,
        input: Tensor<4>,
        path: &str,
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Tensor<4> {
        tap(&format!("{path}@in"), &input.dims());
        let x = self.conv1.forward(input.clone());
        tap(&format!("{path}/conv1"), &x.dims());
        let x = self.bn1.forward(x);
        tap(&format!("{path}/bn1"), &x.dims());
        let x = self.relu.forward(x);
        tap(&format!("{path}/relu1"), &x.dims());
        let x = self.conv2.forward(x);
        tap(&format!("{path}/conv2"), &x.dims());
        let x = self.bn2.forward(x);
        tap(&format!("{path}/bn2"), &x.dims());
        let shortcut = match &self.downsample {
            Some(downsample) => {
                let down = format!("{path}/downsample");
                tap(&format!("{down}@in"), &input.dims());
                let s = downsample.conv.forward(input);
                tap(&format!("{down}/conv"), &s.dims());
                let s = downsample.bn.forward(s);
                tap(&format!("{down}/bn"), &s.dims());
                tap(&down, &s.dims());
                s
            }
            None => input,
        };
        let x = x + shortcut;
        tap(&format!("{path}/add"), &x.dims());
        let x = self.relu.forward(x);
        tap(&format!("{path}/relu2"), &x.dims());
        tap(path, &x.dims());
        x
    }
}

/// A convolution's descriptor which moves `stride` pixels at a time.
fn describe_conv(id: &str, from: usize, to: usize, kernel: usize, stride: usize) -> Node {
    layer::conv2d(id, from, to, kernel, false).param("stride", stride)
}

/// `[B, channels, H/2^level, W/2^level]`, as an edge's shape.
fn shape(channels: usize, level: usize) -> [String; 4] {
    [
        "B".to_string(),
        channels.to_string(),
        halved("H", level),
        halved("W", level),
    ]
}

/// The slices of a shape, which is what [`Node::edge`] takes.
fn refs(dims: &[String; 4]) -> [&str; 4] {
    [&dims[0], &dims[1], &dims[2], &dims[3]]
}

/// The descriptor of a basic block from `from` channels at `level` halvings
/// to `to` at `level + 1` where it strides, `level` where it does not.
fn describe_block(id: &str, from: usize, to: usize, level: usize, stride: usize) -> Node {
    let out_level = if stride == 2 { level + 1 } else { level };
    let (i, o) = (shape(from, level), shape(to, out_level));
    let mut node = Node::new(id, "basic_block", "Basic block")
        .summary(&format!(
            "2 × conv 3×3 with batch norm, and a shortcut, {from}→{to}{}",
            if stride == 2 { ", halving" } else { "" }
        ))
        .param("in_channels", from)
        .param("out_channels", to)
        .param("stride", stride)
        .child(describe_conv("conv1", from, to, 3, stride))
        .child(layer::batch_norm("bn1", to))
        .child(layer::relu("relu1"))
        .child(describe_conv("conv2", to, to, 3, 1))
        .child(layer::batch_norm("bn2", to));
    let downsample = from != to || stride != 1;
    if downsample {
        node = node.child(
            Node::new("downsample", "group", "Downsample")
                .summary("the shortcut made the block's shape: conv 1×1 and batch norm")
                .child(describe_conv("conv", from, to, 1, stride))
                .child(layer::batch_norm("bn", to))
                .edge("@in", "conv", &refs(&i))
                .edge("conv", "bn", &refs(&o))
                .edge("bn", "@out", &refs(&o)),
        );
    }
    node = node
        .child(
            Node::new("add", "add", "Add").summary("the block's answer and the shortcut, summed"),
        )
        .child(layer::relu("relu2"))
        .edge("@in", "conv1", &refs(&i))
        .edge("conv1", "bn1", &refs(&o))
        .edge("bn1", "relu1", &refs(&o))
        .edge("relu1", "conv2", &refs(&o))
        .edge("conv2", "bn2", &refs(&o))
        .edge("bn2", "add:x", &refs(&o));
    node = if downsample {
        node.edge("@in", "downsample", &refs(&i))
            .edge("downsample", "add:shortcut", &refs(&o))
    } else {
        node.edge("@in", "add:shortcut", &refs(&i))
    };
    node.edge("add", "relu2", &refs(&o))
        .edge("relu2", "@out", &refs(&o))
}

/// The encoder's descriptor, for an `image` of `in_channels`: its ports
/// are `@out:stem` and `@out:stage1` to `@out:stage4`, each what
/// [`Features`] holds.
pub fn describe(backbone: Backbone, id: &str) -> Node {
    let blocks = backbone.blocks();
    let mut encoder = Node::new(id, "group", "ResNet encoder")
        .summary(&format!(
            "{} pretrained on ImageNet: a stem, then four stages of {} basic blocks",
            match backbone {
                Backbone::ResNet18 => "ResNet-18",
                Backbone::ResNet34 => "ResNet-34",
            },
            blocks
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", "),
        ))
        .param("backbone", backbone.name())
        .child(describe_conv("conv1", 3, STEM_CHANNELS, 7, 2))
        .child(layer::batch_norm("bn1", STEM_CHANNELS))
        .child(layer::relu("relu"))
        .child(
            Node::new("maxpool", "max_pool2d", "MaxPool 3×3")
                .summary("halves height and width")
                .param("kernel", 3)
                .param("stride", 2)
                .param("padding", 1),
        )
        .edge("@in", "conv1", &refs(&shape(3, 0)))
        .edge("conv1", "bn1", &refs(&shape(STEM_CHANNELS, 1)))
        .edge("bn1", "relu", &refs(&shape(STEM_CHANNELS, 1)))
        .edge("relu", "maxpool", &refs(&shape(STEM_CHANNELS, 1)))
        .edge("relu", "@out:stem", &refs(&shape(STEM_CHANNELS, 1)))
        .edge("maxpool", "layer1", &refs(&shape(STEM_CHANNELS, 2)));

    let mut from = STEM_CHANNELS;
    for (stage, (&count, &width)) in blocks.iter().zip(STAGE_CHANNELS.iter()).enumerate() {
        // The stage's input is at `level` halvings, its output at
        // `out_level`: the first stage keeps the stem's size.
        let level = if stage == 0 { 2 } else { stage + 1 };
        let out_level = stage + 2;
        let id = format!("stage{}", stage + 1);
        let name = format!("layer{}", stage + 1);
        let mut group = Node::new(&name, "group", &format!("Stage {}", stage + 1))
            .summary(&format!("{count} basic blocks, {width} channels"))
            .param("blocks", count);
        for index in 0..count {
            let (in_channels, stride, at) = if index == 0 {
                (from, if stage == 0 { 1 } else { 2 }, level)
            } else {
                (width, 1, out_level)
            };
            group = group.child(describe_block(
                &index.to_string(),
                in_channels,
                width,
                at,
                stride,
            ));
            let before = if index == 0 {
                "@in".to_string()
            } else {
                (index - 1).to_string()
            };
            let before_shape = if index == 0 {
                shape(from, level)
            } else {
                shape(width, out_level)
            };
            group = group.edge(&before, &index.to_string(), &refs(&before_shape));
        }
        group = group.edge(
            &(count - 1).to_string(),
            "@out",
            &refs(&shape(width, out_level)),
        );
        encoder = encoder.child(group);
        encoder = encoder.edge(
            &name,
            &format!("@out:{id}"),
            &refs(&shape(width, out_level)),
        );
        if stage < 3 {
            encoder = encoder.edge(
                &name,
                &format!("layer{}", stage + 2),
                &refs(&shape(width, out_level)),
            );
        }
        from = width;
    }
    encoder
}

/// Loads ImageNet weights into `encoder` out of `file`, a `.safetensors` —
/// what Hugging Face publishes both timm's ResNets and torchvision's in
/// (`timm/resnet34.a1_in1k`, `timm/resnet34.tv_in1k`).
///
/// Every weight of the encoder has to be in the file, with the shape it
/// has here: one missing or misshapen is an error naming it, since an
/// encoder half pretrained is not what a run asked for. What is in the file
/// and not in the encoder — the classifier, and the count of batches PyTorch
/// keeps beside each normalization — is left unread.
pub fn load_pretrained(encoder: ResNet, file: &Path) -> Result<ResNet, String> {
    if !file.is_file() {
        return Err(format!("{} is not a file", file.display()));
    }
    let mut encoder = encoder;
    let mut store = SafetensorsStore::from_file(file)
        .with_from_adapter(PyTorchToBurnAdapter)
        .with_key_remapping(r"\.downsample\.0\.", ".downsample.conv.")
        .with_key_remapping(r"\.downsample\.1\.", ".downsample.bn.")
        .allow_partial(true);
    let result = encoder.load_from(&mut store).map_err(|e| {
        format!(
            "cannot read the encoder's weights from {} (a .safetensors is wanted): {e}",
            file.display()
        )
    })?;

    if !result.missing.is_empty() || !result.errors.is_empty() {
        let mut problems: Vec<String> = result
            .missing
            .iter()
            .take(8)
            .map(|(path, _)| format!("{path} is not in it"))
            .collect();
        problems.extend(result.errors.iter().take(8).map(|e| e.to_string()));
        return Err(format!(
            "{} is not a {} the encoder can be loaded from ({} missing, {} wrong): {}",
            file.display(),
            "ResNet",
            result.missing.len(),
            result.errors.len(),
            problems.join("; "),
        ));
    }
    Ok(encoder)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::Module;

    #[test]
    fn the_stages_halve_the_picture_and_widen_it() {
        let device = Device::flex();
        let encoder = ResNetConfig::new(Backbone::ResNet18).init(&device);
        let features = encoder.forward(Tensor::zeros([2, 3, 64, 96], &device));
        assert_eq!(features.stem.dims(), [2, 64, 32, 48]);
        let dims: Vec<[usize; 4]> = features.stages.iter().map(|s| s.dims()).collect();
        assert_eq!(
            dims,
            [
                [2, 64, 16, 24],
                [2, 128, 8, 12],
                [2, 256, 4, 6],
                [2, 512, 2, 3]
            ]
        );
    }

    /// The weights torchvision's ResNets have, less the classifier: what the
    /// published ones hold.
    #[test]
    fn the_encoder_has_as_many_weights_as_torchvision_says() {
        let device = Device::flex();
        // torchvision's counts without the classifier's 513,000, plus the
        // two running statistics of each normalization, which burn counts as
        // values and PyTorch keeps as buffers.
        for (backbone, weights) in [
            (Backbone::ResNet18, 11_689_512 - 513_000),
            (Backbone::ResNet34, 21_797_672 - 513_000),
        ] {
            let encoder = ResNetConfig::new(backbone).init(&device);
            let norms: usize = norm_channels(backbone);
            assert_eq!(encoder.num_params(), weights + 2 * norms, "{backbone:?}");
            assert_eq!(
                describe(backbone, "encoder").param_count,
                encoder.num_params() as u64
            );
        }
    }

    /// The published ImageNet weights load whole, and an encoder of the other
    /// depth does not take them. Needs the files, so it runs where
    /// `MAURO_RESNET_WEIGHTS` names a folder holding `resnet18.safetensors`
    /// and `resnet34.safetensors` (timm's `resnet18.a1_in1k` and
    /// `resnet34.a1_in1k`).
    #[test]
    #[ignore = "needs the ImageNet weights: set MAURO_RESNET_WEIGHTS"]
    fn the_imagenet_weights_load_whole() {
        let folder = std::path::PathBuf::from(
            std::env::var("MAURO_RESNET_WEIGHTS").expect("MAURO_RESNET_WEIGHTS"),
        );
        let device = Device::flex();
        for backbone in [Backbone::ResNet18, Backbone::ResNet34] {
            let file = folder.join(format!("{}.safetensors", backbone.name()));
            let random = ResNetConfig::new(backbone).init(&device);
            let before = random
                .conv1
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let loaded = load_pretrained(random, &file).expect("the weights load");
            let after = loaded
                .conv1
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_ne!(before, after, "{backbone:?}: the stem was not replaced");
            // A trained normalization's running variance is not the one it
            // starts with.
            let var = loaded
                .bn1
                .running_var
                .value()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(var.iter().any(|v| (v - 1.0).abs() > 1e-3), "{backbone:?}");
        }
        let wrong = ResNetConfig::new(Backbone::ResNet34).init(&device);
        let error = load_pretrained(wrong, &folder.join("resnet18.safetensors"))
            .expect_err("ResNet-18's weights are not ResNet-34's");
        assert!(error.contains("missing"), "{error}");
    }

    /// How many channels the normalizations of a ResNet have between them.
    fn norm_channels(backbone: Backbone) -> usize {
        let mut channels = STEM_CHANNELS;
        let mut from = STEM_CHANNELS;
        for (stage, (&count, &width)) in backbone
            .blocks()
            .iter()
            .zip(STAGE_CHANNELS.iter())
            .enumerate()
        {
            channels += count * 2 * width;
            if from != width || stage > 0 {
                channels += width;
            }
            from = width;
        }
        channels
    }
}
