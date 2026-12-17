//! The OpenStreetMap branch of the photo network: a light encoder of
//! OpenStreetMap's classes, whose features are added to the photo's at
//! every scale (see `mds/PhotoOsm.md`).
//!
//! OpenStreetMap comes in as a one-hot of the network's own classes (see
//! [`crate::net::photo::data::PhotoBatch::osm`]): already what a pixel is,
//! not what it looks like, so it needs nothing like the ResNet the photo
//! goes through. A double convolution at full size, then a halving and a
//! narrow double convolution at each scale down to a thirty-second
//! ([`OSM_CHANNELS`] wide), gives it features at the six sizes the photo
//! network has tensors at: the full resolution branch (`H`), the ResNet's
//! stem (`H/2`) and its four stages (`H/4` to `H/32`).
//!
//! At each of them a **1×1 convolution** brings the features to the width
//! of the photo's tensor there, and they are **added** to it. The 1×1
//! convolutions start at **nought**, weights and bias: a network just built
//! with this branch computes exactly what the same network without it does,
//! which is what lets a run start from the weights of a photo-only one and
//! learn OpenStreetMap as a correction to it. Adding, rather than putting
//! the two side by side, keeps every layer of the photo network the shape
//! it had.

use burn::config::Config;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::Initializer;
use burn::tensor::{Device, Tensor};

use crate::net::blocks::{describe_double_conv, DoubleConv, DoubleConvConfig};
use crate::net::describe::{halved, layer, Node};

/// The widths of the branch at each of its six sizes, from full size down
/// to a thirty-second.
pub const OSM_CHANNELS: [usize; 6] = [16, 32, 64, 128, 128, 256];

/// How many sizes the branch has features at.
pub const OSM_LEVELS: usize = OSM_CHANNELS.len();

/// What an [`OsmBranch`] is to be built as.
#[derive(Config, Debug)]
pub struct OsmBranchConfig {
    /// How many channels OpenStreetMap's one-hot has: the network's classes.
    pub classes: usize,
    /// The width of the photo's tensor at each size, from full size down,
    /// which each level's features are brought to.
    pub targets: [usize; OSM_LEVELS],
}

impl OsmBranchConfig {
    /// Builds the branch on `device`, its projections at nought.
    pub fn init(&self, device: &Device) -> OsmBranch {
        let mut from = self.classes;
        let mut levels = Vec::with_capacity(OSM_LEVELS);
        for &to in &OSM_CHANNELS {
            levels.push(DoubleConvConfig::new(from, to).init(device));
            from = to;
        }
        OsmBranch {
            levels,
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            project: OSM_CHANNELS
                .iter()
                .zip(&self.targets)
                .map(|(&width, &target)| {
                    Conv2dConfig::new([width, target], [1, 1])
                        .with_initializer(Initializer::Zeros)
                        .init(device)
                })
                .collect(),
        }
    }

    /// What the branch is, as [`crate::net::describe`] writes it down: from
    /// `@in`, the one-hot at full size, to `@out:out0` … `@out:out5`, the
    /// projected features at each size.
    pub fn describe(&self, id: &str) -> Node {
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
        let mut node = Node::new(id, "group", "OpenStreetMap branch")
            .summary(
                "OpenStreetMap's classes, one-hot: a double conv at each size, H to H/32, each \
                 brought by a 1×1 conv (from nought) to the photo's width there",
            )
            .param("levels", OSM_LEVELS);
        let mut from = self.classes;
        for (level, (&width, &target)) in OSM_CHANNELS.iter().zip(&self.targets).enumerate() {
            let (h, w) = (halved("H", level), halved("W", level));
            let name = format!("level{level}");
            let before = if level == 0 {
                "@in".to_string()
            } else {
                let pool = format!("pool{level}");
                node = node.child(layer::max_pool(&pool)).edge(
                    &format!("level{}", level - 1),
                    &pool,
                    &refs(&shape(from, level - 1)),
                );
                pool
            };
            node = node
                .child(describe_double_conv(&name, from, width, &h, &w))
                .child(
                    layer::conv2d(&format!("project{level}"), width, target, 1, true)
                        .summary(&format!("{width}→{target}, from nought")),
                )
                .edge(&before, &name, &refs(&shape(from, level)))
                .edge(
                    &name,
                    &format!("project{level}"),
                    &refs(&shape(width, level)),
                )
                .edge(
                    &format!("project{level}"),
                    &format!("@out:out{level}"),
                    &refs(&shape(target, level)),
                );
            from = width;
        }
        node
    }
}

/// The OpenStreetMap branch.
#[derive(Module, Debug)]
pub struct OsmBranch {
    /// A double convolution at each size, full size first.
    levels: Vec<DoubleConv>,
    /// The halving between two sizes.
    pool: MaxPool2d,
    /// The 1×1 convolutions to the photo's widths, one a size.
    project: Vec<Conv2d>,
}

impl OsmBranch {
    /// The features to add to the photo's at each size, full size first,
    /// for a one-hot `[B, classes, H, W]` whose sides divide by 32.
    pub fn forward(&self, osm: Tensor<4>) -> Vec<Tensor<4>> {
        self.forward_tapped(osm, "", &mut |_, _| {})
    }

    /// [`OsmBranch::forward`], reporting every tensor to `tap` under `path`
    /// as [`OsmBranchConfig::describe`] names it.
    pub(crate) fn forward_tapped(
        &self,
        osm: Tensor<4>,
        path: &str,
        tap: &mut dyn FnMut(&str, &[usize]),
    ) -> Vec<Tensor<4>> {
        tap(&format!("{path}@in"), &osm.dims());
        let mut x = osm;
        let mut out = Vec::with_capacity(OSM_LEVELS);
        for (level, (block, project)) in self.levels.iter().zip(&self.project).enumerate() {
            if level > 0 {
                x = self.pool.forward(x);
                tap(&format!("{path}/pool{level}"), &x.dims());
            }
            x = block.forward_tapped(x, &format!("{path}/level{level}"), tap);
            let projected = project.forward(x.clone());
            tap(&format!("{path}/project{level}"), &projected.dims());
            out.push(projected);
        }
        out
    }

    /// The branch with its projections drawn at random instead of at
    /// nought, so that a test can see OpenStreetMap change the answer.
    #[cfg(test)]
    pub(crate) fn with_random_projections(mut self, device: &Device) -> OsmBranch {
        for project in &mut self.project {
            let [to, from, _, _] = project.weight.dims();
            *project = Conv2dConfig::new([from, to], [1, 1]).init(device);
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_branch_starts_at_nought_at_every_size() {
        let device = Device::flex();
        let targets = [32, 64, 64, 128, 256, 512];
        let branch = OsmBranchConfig::new(7, targets).init(&device);
        let out = branch.forward(Tensor::ones([2, 7, 64, 32], &device));
        assert_eq!(out.len(), OSM_LEVELS);
        for (level, (tensor, &target)) in out.into_iter().zip(&targets).enumerate() {
            assert_eq!(tensor.dims(), [2, target, 64 >> level, 32 >> level]);
            let largest: f32 = tensor.abs().max().into_scalar();
            assert_eq!(largest, 0.0);
        }
    }
}
