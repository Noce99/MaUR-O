//! A trained terrain network's answer for a picture, as OrMaI's shapes: what
//! `mauro net terrain image-to-mask` writes for each map, to be proposed on
//! `/label/mask` and corrected by hand.

use std::path::Path;

use burn::tensor::Device;
use image::{GrayImage, RgbImage};
use serde::Serialize;

use super::augment::TERRAIN;
use super::evaluate::{cut, read_chances};
use super::shapes::{draw, shapes_of, ShapeSettings, Shapes};
use super::training::{TerrainTrainingConfig, Trained};
use crate::bus::csv_fields;
use crate::net::overprint::data::Split;

/// What one picture was read as.
#[derive(Clone, Debug, Serialize)]
pub struct Proposal {
    /// The map's key, where the picture is one of a dataset's; else its
    /// file's name without the extension.
    pub key: String,
    /// The picture's file.
    pub image: String,
    /// The picture's size, which the shapes are in pixels of.
    pub width: u32,
    /// The picture's size.
    pub height: u32,
    /// The run which read it, and its weights.
    pub model: String,
    /// The share of the picture the shapes make terrain.
    pub terrain: f64,
    /// The mask as OrMaI keeps one.
    pub mask: Shapes,
}

/// The name a run's answers go by: its folder's name, and the weights'.
pub fn model_name(run: &Path, weights: &Path) -> String {
    let name = |p: &Path| {
        p.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    format!("{}/{}", name(run), name(weights))
}

/// Reads `image` with `model` and turns the answer into shapes in the
/// picture's own pixels; returns them and the mask they draw at its size.
pub fn propose(
    model: &Trained,
    config: &TerrainTrainingConfig,
    image: &RgbImage,
    settings: &ShapeSettings,
    device: &Device,
) -> (Shapes, GrayImage) {
    let (w, h) = image.dimensions();
    let chances = read_chances(
        model,
        image,
        config.long_side,
        config.network().multiple(),
        device,
    );
    let small = cut(&chances);
    let scale = (
        w as f64 / small.width() as f64,
        h as f64 / small.height() as f64,
    );
    let shapes = shapes_of(&small, scale, settings);
    let mask = draw(&shapes, w, h);
    (shapes, mask)
}

/// The share of `mask` that is terrain.
pub fn terrain_share(mask: &GrayImage) -> f64 {
    let n = mask.pixels().filter(|p| p.0[0] == TERRAIN).count();
    n as f64 / (mask.width() as f64 * mask.height() as f64).max(1.0)
}

/// The keys of the maps of `split` in a dataset folder's `labels.csv` (the
/// overprint dataset's or the mask dataset's: any with a `key` and a
/// `split` column), in its order.
pub fn keys_of_split(folder: &Path, split: Split) -> Result<Vec<String>, String> {
    let path = folder.join("labels.csv");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = csv_fields(
        lines
            .next()
            .ok_or_else(|| format!("{}: empty", path.display()))?,
    );
    let column = |name: &str| {
        header
            .iter()
            .position(|h| h.trim() == name)
            .ok_or_else(|| format!("{}: no column \"{name}\"", path.display()))
    };
    let (key, at) = (column("key")?, column("split")?);
    Ok(lines
        .map(csv_fields)
        .filter(|fields| fields.get(at).map(|s| s.trim()) == Some(split.as_str()))
        .filter_map(|fields| fields.get(key).map(|k| k.trim().to_string()))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_keys_of_a_split_are_read_whatever_the_other_columns() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("labels.csv"),
            "answer,key,dir,split\ncourse,1,\"a, b\",train\nclean,2,c,test\nclean,3,d,train\n",
        )
        .unwrap();
        assert_eq!(
            keys_of_split(dir.path(), Split::Train).unwrap(),
            vec!["1", "3"]
        );
        assert!(keys_of_split(dir.path(), Split::Val).unwrap().is_empty());
    }
}
