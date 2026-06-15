#![warn(missing_docs)]

//! Shared types and contracts for the mana-vision workspace.
//!
//! This crate provides the foundational types used across all mana-vision crates:
//! model task classification, inference configuration, result containers,
//! error handling, metadata parsing, and COCO pose skeleton topology.
//!
//! # Design
//!
//! `mana-core` is the **Shared Kernel** — every other crate depends on it
//! but it depends on no heavy infrastructure (just serde, ndarray, thiserror).
//!
//! # Feature flags
//!
//! - `yaml` — enables [`ModelMetadata::from_yaml`] for parsing Ultralytics
//!   `metadata.yaml` files.

pub mod config;
pub mod dims;
pub mod error;
pub mod metadata;
pub mod results;
pub mod skeleton;
pub mod task;

pub use config::{Device, InferenceConfig, NmsParams};
pub use dims::Dims;
pub use error::ManaError;
pub use metadata::ModelMetadata;
pub use results::{
    build_annotation_json, format_detections, AnnotationFile, BboxJson, Boxes, BranchResults,
    CropRect, DetectionJson, ImageInfo, KeypointJson, Polygon, Polygons, Results, Speed,
};
pub use skeleton::{COCO_KPT_COLORS, COCO_LIMB_COLORS, COCO_SKELETON};
pub use task::Task;
