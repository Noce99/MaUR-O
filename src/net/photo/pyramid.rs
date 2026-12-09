//! Pyramid pooling (PSPNet's): what the whole photo looks like, put beside
//! every pixel of the encoder's deepest stage before the decoder reads it.
//!
//! The classes the photo network finds hardest are the ones a pixel's own
//! neighbourhood does not settle: a lawn is open land in a park and private
//! ground behind a house, and the difference is what is *around* it. The
//! deepest stage of a ResNet sees far, but not evenly: most of what a pixel
//! there knows comes from close by. So the stage is averaged down to a
//! 1×1, a 2×2, a 3×3 and a 6×6 grid ([`BINS`]) — the whole frame, its
//! halves, its thirds, its sixths — each grid is narrowed by a 1×1
//! convolution, stretched back to the stage's size, and laid beside it; a
//! 3×3 convolution then makes the stage's width out of the lot, so the
//! decoder on it is the same as without.
//!
//! ```text
//!            ┌─ pool 1×1 ─ conv 1×1 ─ BN ─ ReLU ─ upsample ─┐
//!            ├─ pool 2×2 ─ conv 1×1 ─ BN ─ ReLU ─ upsample ─┤
//!   stage4 ──┼─ pool 3×3 ─ conv 1×1 ─ BN ─ ReLU ─ upsample ─┼─ concat ─ conv 3×3 ─ BN ─ ReLU
//!            ├─ pool 6×6 ─ conv 1×1 ─ BN ─ ReLU ─ upsample ─┤
//!            └──────────────────────────────────────────────┘
//! ```

use burn::config::Config;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, PaddingConfig2d, Relu};
use burn::tensor::module::{adaptive_avg_pool2d, interpolate};
use burn::tensor::ops::{InterpolateMode, InterpolateOptions};
use burn::tensor::{Device, Tensor};

use crate::net::describe::{layer, Node};

/// The grids the stage is averaged down to, coarsest first.
pub const BINS: [usize; 4] = [1, 2, 3, 6];

/// What a [`PyramidPooling`] is to be built as.
#[derive(Config, Debug)]
pub struct PyramidPoolingConfig {
    /// Channels in, and out.
    pub channels: usize,
}

impl PyramidPoolingConfig {
    /// The width of each grid's branch: a quarter of the stage's, so the
    /// four together are as wide as the stage.
    fn branch_channels(&self) -> usize {
        self.channels / BINS.len()
    }

    /// The width of what the last convolution reads: the stage and its
    /// branches side by side.
    fn joined_channels(&self) -> usize {
        self.channels + BINS.len() * self.branch_channels()
    }

    /// Builds the block on `device`.
    pub fn init(&self, device: &Device) -> PyramidPooling {
        let branch = self.branch_channels();
        PyramidPooling {
            bins: BINS
                .iter()
                .map(|_| PoolBranch {
                    conv: Conv2dConfig::new([self.channels, branch], [1, 1])
                        .with_bias(false)
                        .init(device),
                    norm: BatchNormConfig::new(branch).init(device),
                })
                .collect(),
            fuse: Conv2dConfig::new([self.joined_channels(), self.channels], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false)
                .init(device),
            fuse_norm: BatchNormConfig::new(self.channels).init(device),
            relu: Relu::new(),
        }
    }

    /// The descriptor of the block, `id`, on a picture of `h` by `w`: what
    /// [`PyramidPooling::forward`] reports to a test, node for node.
    pub fn describe(&self, id: &str, h: &str, w: &str) -> Node {
        let (channels, branch, joined) = (
            self.channels.to_string(),
            self.branch_channels().to_string(),
            self.joined_channels().to_string(),
        );
        let at = |c: &str| -> [String; 4] {
            ["B".to_string(), c.to_string(), h.to_string(), w.to_string()]
        };
        fn refs(dims: &[String; 4]) -> [&str; 4] {
            [&dims[0], &dims[1], &dims[2], &dims[3]]
        }

        let mut node = Node::new(id, "pyramid_pooling", "Pyramid pooling")
            .summary(&format!(
                "the stage averaged to {} grids, stretched back beside it, {}→{}",
                BINS.map(|b| format!("{b}×{b}")).join(", "),
                joined,
                channels,
            ))
            .param("channels", self.channels)
            .param("bins", BINS.to_vec());
        for bin in BINS {
            let grid = |c: &str| -> [String; 4] {
                [
                    "B".to_string(),
                    c.to_string(),
                    bin.to_string(),
                    bin.to_string(),
                ]
            };
            let name = format!("bin{bin}");
            let branch_node = Node::new(&name, "group", &format!("Grid {bin}×{bin}"))
                .summary(&format!(
                    "averaged to {bin}×{bin}, {channels}→{branch}, stretched back"
                ))
                .child(
                    Node::new(
                        "pool",
                        "adaptive_avg_pool2d",
                        &format!("AvgPool to {bin}×{bin}"),
                    )
                    .param("output_size", bin),
                )
                .child(layer::conv2d(
                    "conv",
                    self.channels,
                    self.branch_channels(),
                    1,
                    false,
                ))
                .child(layer::batch_norm("norm", self.branch_channels()))
                .child(layer::relu("relu"))
                .child(
                    Node::new("upsample", "interpolate", "Nearest upsample")
                        .summary("back to the stage's size")
                        .param("mode", "nearest"),
                )
                .edge("@in", "pool", &refs(&at(&channels)))
                .edge("pool", "conv", &refs(&grid(&channels)))
                .edge("conv", "norm", &refs(&grid(&branch)))
                .edge("norm", "relu", &refs(&grid(&branch)))
                .edge("relu", "upsample", &refs(&grid(&branch)))
                .edge("upsample", "@out", &refs(&at(&branch)));
            node = node
                .child(branch_node)
                .edge("@in", &name, &refs(&at(&channels)))
                .edge(&name, "concat", &refs(&at(&branch)));
        }
        node.child(
            Node::new("concat", "concat", "Concat")
                .summary("the stage and its grids side by side")
                .param("axis", 1),
        )
        .child(layer::conv2d(
            "fuse",
            self.joined_channels(),
            self.channels,
            3,
            false,
        ))
        .child(layer::batch_norm("fuse_norm", self.channels))
        .child(layer::relu("relu"))
        .edge("@in", "concat", &refs(&at(&channels)))
        .edge("concat", "fuse", &refs(&at(&joined)))
        .edge("fuse", "fuse_norm", &refs(&at(&channels)))
        .edge("fuse_norm", "relu", &refs(&at(&channels)))
        .edge("relu", "@out", &refs(&at(&channels)))
    }
}

/// One grid of the pyramid: the 1×1 convolution which narrows it and its
/// normalization.
#[derive(Module, Debug)]
pub struct PoolBranch {
    conv: Conv2d,
    norm: BatchNorm,
}

/// Pyramid pooling — see the [module](self) documentation.
#[derive(Module, Debug)]
pub struct PyramidPooling {
    /// One branch per grid of [`BINS`], in its order.
    bins: Vec<PoolBranch>,
    /// What makes the stage's width out of the stage and its grids.
    fuse: Conv2d,
    fuse_norm: BatchNorm,
    relu: Relu,
}

impl PyramidPooling {
    /// `[B, C, h, w]` to `[B, C, h, w]`.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.forward_tapped(x, "", &mut |_, _| {})
    }

    /// [`PyramidPooling::forward`], reporting each tensor to `tap` under
    /// `path` as [`PyramidPoolingConfig::describe`] names it.
    pub(crate) fn forward_tapped(
        &self,
        x: Tensor<4>,
        path: &str,
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Tensor<4> {
        tap(&format!("{path}@in"), &x.dims());
        let [_, _, h, w] = x.dims();
        let mut joined = vec![x.clone()];
        for (branch, bin) in self.bins.iter().zip(BINS) {
            let at = format!("{path}/bin{bin}");
            tap(&format!("{at}@in"), &x.dims());
            let y = adaptive_avg_pool2d(x.clone(), [bin, bin]);
            tap(&format!("{at}/pool"), &y.dims());
            let y = branch.conv.forward(y);
            tap(&format!("{at}/conv"), &y.dims());
            let y = branch.norm.forward(y);
            tap(&format!("{at}/norm"), &y.dims());
            let y = self.relu.forward(y);
            tap(&format!("{at}/relu"), &y.dims());
            // Nearest, not bilinear as PSPNet has it: burn's CUDA backend
            // (burn-cubecl 0.22) has the backward of nearest only, and
            // bilinear panics on the first training step. Each grid cell is
            // copied over the part of the stage it was averaged out of.
            let y = interpolate(
                y,
                InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([h, w]),
            );
            tap(&format!("{at}/upsample"), &y.dims());
            tap(&at, &y.dims());
            joined.push(y);
        }
        let x = Tensor::cat(joined, 1);
        tap(&format!("{path}/concat"), &x.dims());
        let x = self.fuse.forward(x);
        tap(&format!("{path}/fuse"), &x.dims());
        let x = self.fuse_norm.forward(x);
        tap(&format!("{path}/fuse_norm"), &x.dims());
        let x = self.relu.forward(x);
        tap(&format!("{path}/relu"), &x.dims());
        tap(path, &x.dims());
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block keeps the stage's shape, even where the stage is smaller
    /// than the finest grid (a small crop's thirty-second).
    #[test]
    fn the_stage_comes_out_the_shape_it_went_in() {
        let device = Device::flex();
        let block = PyramidPoolingConfig::new(32).init(&device);
        for [h, w] in [[16, 16], [2, 3], [1, 1]] {
            let y = block.forward(Tensor::ones([2, 32, h, w], &device));
            assert_eq!(y.dims(), [2, 32, h, w]);
        }
    }
}
