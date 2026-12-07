//! The blocks the U-Nets here are built of, shared between them: the
//! double convolution every level of an encoder or a decoder is, and the
//! step back up a decoder takes, with the descriptors which say what each
//! is (see [`crate::net::describe`]).
//!
//! [`crate::net::unet`] builds a whole network out of nothing else;
//! [`crate::net::tree`] uses the double convolution for its encoder; and
//! [`crate::net::photo::unet`] puts the decoder on a pretrained ResNet,
//! whose skip connections are not as wide as the step they join — which is
//! what [`UpBlockConfig::skip_channels`] is for.

use burn::config::Config;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, PaddingConfig2d, Relu};
use burn::tensor::{Device, Tensor};

use crate::net::describe::{halved, layer, Node};

/// Convolution, normalization, rectifier — twice, which is the block a U-Net
/// is built out of at every level.
///
/// The padding keeps the picture the size it came in at, so the only thing
/// which changes a resolution here is the pooling and the doubling.
#[derive(Module, Debug)]
pub struct DoubleConv {
    first: Conv2d,
    first_norm: BatchNorm,
    second: Conv2d,
    second_norm: BatchNorm,
    relu: Relu,
}

/// What a [`DoubleConv`] is to be built as.
#[derive(Config, Debug)]
pub struct DoubleConvConfig {
    /// Channels in.
    pub in_channels: usize,
    /// Channels out, of both convolutions.
    pub out_channels: usize,
}

impl DoubleConvConfig {
    /// Builds the block on `device`.
    pub fn init(&self, device: &Device) -> DoubleConv {
        let conv = |from: usize, to: usize| {
            Conv2dConfig::new([from, to], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                // The bias would be subtracted straight back out by the
                // normalization which follows it.
                .with_bias(false)
                .init(device)
        };
        DoubleConv {
            first: conv(self.in_channels, self.out_channels),
            first_norm: BatchNormConfig::new(self.out_channels).init(device),
            second: conv(self.out_channels, self.out_channels),
            second_norm: BatchNormConfig::new(self.out_channels).init(device),
            relu: Relu::new(),
        }
    }
}

impl DoubleConv {
    /// How many of this block's two normalizations' channels have no finite
    /// variance — see [`crate::net::unet::UNet::constant_channels`].
    pub(crate) fn constant_channels(&self) -> usize {
        [&self.first_norm, &self.second_norm]
            .into_iter()
            .map(|norm| {
                norm.running_var
                    .value()
                    .into_data()
                    .iter::<f32>()
                    .filter(|variance| !variance.is_finite())
                    .count()
            })
            .sum()
    }

    /// `[batch, in, h, w]` to `[batch, out, h, w]`.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.forward_tapped(x, "", &mut |_, _| {})
    }

    /// [`DoubleConv::forward`], reporting each tensor to `tap` as
    /// `{path}/conv1`, `{path}/norm1`, … — see [`describe_double_conv`].
    pub(crate) fn forward_tapped(
        &self,
        x: Tensor<4>,
        path: &str,
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Tensor<4> {
        tap(&format!("{path}@in"), &x.dims());
        let x = self.first.forward(x);
        tap(&format!("{path}/conv1"), &x.dims());
        let x = self.first_norm.forward(x);
        tap(&format!("{path}/norm1"), &x.dims());
        let x = self.relu.forward(x);
        tap(&format!("{path}/relu1"), &x.dims());
        let x = self.second.forward(x);
        tap(&format!("{path}/conv2"), &x.dims());
        let x = self.second_norm.forward(x);
        tap(&format!("{path}/norm2"), &x.dims());
        let x = self.relu.forward(x);
        tap(&format!("{path}/relu2"), &x.dims());
        tap(path, &x.dims());
        x
    }
}

/// One step back up: double the picture, put the skip connection back beside
/// it, and make something of the two together.
#[derive(Module, Debug)]
pub struct UpBlock {
    /// The learned doubling. A plain interpolation would do, but a
    /// transposed convolution lets the network decide what a doubled pixel
    /// looks like, which is most of what the decoder is for.
    upsample: ConvTranspose2d,
    /// Reads the doubled picture and the skip connection as one.
    pub(crate) conv: DoubleConv,
}

/// What an [`UpBlock`] is to be built as.
#[derive(Config, Debug)]
pub struct UpBlockConfig {
    /// Channels coming up from below.
    pub in_channels: usize,
    /// Channels out.
    pub out_channels: usize,
    /// Channels the skip connection brings: `None` for as many as come out,
    /// which is what a U-Net whose encoder and decoder mirror each other has.
    #[config(default = "None")]
    pub skip_channels: Option<usize>,
}

impl UpBlockConfig {
    /// Builds the block on `device`.
    pub fn init(&self, device: &Device) -> UpBlock {
        UpBlock {
            // Kernel two, stride two: every pixel becomes exactly the two by
            // two it was pooled out of, with no overlap to leave a
            // chequerboard behind.
            upsample: ConvTranspose2dConfig::new([self.in_channels, self.out_channels], [2, 2])
                .with_stride([2, 2])
                .init(device),
            // The doubled picture and the skip connection, side by side.
            conv: DoubleConvConfig::new(
                self.out_channels + self.skip_channels.unwrap_or(self.out_channels),
                self.out_channels,
            )
            .init(device),
        }
    }
}

impl UpBlock {
    /// Doubles `x`, concatenates `skip` onto it and convolves the two.
    pub fn forward(&self, x: Tensor<4>, skip: Tensor<4>) -> Tensor<4> {
        self.forward_tapped(x, skip, "", &mut |_, _| {})
    }

    /// [`UpBlock::forward`], reporting each tensor to `tap` under `path`.
    pub(crate) fn forward_tapped(
        &self,
        x: Tensor<4>,
        skip: Tensor<4>,
        path: &str,
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Tensor<4> {
        tap(&format!("{path}@in:x"), &x.dims());
        tap(&format!("{path}@in:skip"), &skip.dims());
        let x = self.upsample.forward(x);
        tap(&format!("{path}/upsample"), &x.dims());
        let x = Tensor::cat(vec![x, skip], 1);
        tap(&format!("{path}/concat"), &x.dims());
        let x = self.conv.forward_tapped(x, &format!("{path}/conv"), tap);
        tap(path, &x.dims());
        x
    }
}

/// The descriptor of a [`DoubleConv`] from `from` to `to` channels, on a
/// picture of `h` by `w` (symbolic or not): what [`DoubleConv::forward_tapped`]
/// reports, node for node.
pub(crate) fn describe_double_conv(id: &str, from: usize, to: usize, h: &str, w: &str) -> Node {
    let shape = |channels: usize| -> [String; 4] {
        [
            "B".to_string(),
            channels.to_string(),
            h.to_string(),
            w.to_string(),
        ]
    };
    let [b, c_in, hh, ww] = shape(from);
    let [_, c_out, _, _] = shape(to);
    let edge = |node: Node, a: &str, z: &str, dims: &[&str; 4]| node.edge(a, z, dims);
    let node = Node::new(id, "double_conv", "Double conv")
        .summary(&format!("2 × (conv 3×3, batch norm, ReLU), {from}→{to}"))
        .param("in_channels", from)
        .param("out_channels", to)
        .child(layer::conv2d("conv1", from, to, 3, false))
        .child(layer::batch_norm("norm1", to))
        .child(layer::relu("relu1"))
        .child(layer::conv2d("conv2", to, to, 3, false))
        .child(layer::batch_norm("norm2", to))
        .child(layer::relu("relu2"));
    let i = [b.as_str(), c_in.as_str(), hh.as_str(), ww.as_str()];
    let o = [b.as_str(), c_out.as_str(), hh.as_str(), ww.as_str()];
    let node = edge(node, "@in", "conv1", &i);
    let node = edge(node, "conv1", "norm1", &o);
    let node = edge(node, "norm1", "relu1", &o);
    let node = edge(node, "relu1", "conv2", &o);
    let node = edge(node, "conv2", "norm2", &o);
    let node = edge(node, "norm2", "relu2", &o);
    edge(node, "relu2", "@out", &o)
}

/// The descriptor of an [`UpBlock`] taking `from` channels at half the
/// picture of `h` by `w` and the skip connection's `to`, to `to` at full size.
pub(crate) fn describe_up_block(id: &str, from: usize, to: usize, level: usize) -> Node {
    describe_up_block_with(
        id,
        from,
        to,
        to,
        (&halved("H", level), &halved("W", level)),
        (&halved("H", level + 1), &halved("W", level + 1)),
    )
}

/// The descriptor of an [`UpBlock`] taking `from` channels at `below` (a
/// height and a width, symbolic or not) and a skip connection of `skip` at
/// `size`, twice as large, to `to` channels at `size`.
pub(crate) fn describe_up_block_with(
    id: &str,
    from: usize,
    skip: usize,
    to: usize,
    size: (&str, &str),
    below: (&str, &str),
) -> Node {
    let ((h, w), (h_below, w_below)) = (size, below);
    let (from_s, skip_s, to_s, cat_s) = (
        from.to_string(),
        skip.to_string(),
        to.to_string(),
        (to + skip).to_string(),
    );
    Node::new(id, "up_block", "Up block")
        .summary("double the picture, join the skip connection, convolve")
        .param("in_channels", from)
        .param("out_channels", to)
        .child(layer::upsample("upsample", from, to))
        .child(
            Node::new("concat", "concat", "Concat")
                .summary("skip connection beside the doubled picture")
                .param("axis", 1),
        )
        .child(describe_double_conv("conv", to + skip, to, h, w))
        .edge("@in:x", "upsample", &["B", &from_s, h_below, w_below])
        .edge("upsample", "concat:x", &["B", &to_s, h, w])
        .edge("@in:skip", "concat:skip", &["B", &skip_s, h, w])
        .edge("concat", "conv", &["B", &cat_s, h, w])
        .edge("conv", "@out", &["B", &to_s, h, w])
}
