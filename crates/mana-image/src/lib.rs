#![warn(missing_docs)]

//! Lightweight image utilities for segmentation mask processing.
//!
//! Provides contour extraction from binary masks and polygon simplification
//! (Douglas-Peucker).  Intended for YOLO segmentation postprocessing where
//! each detection mask is a single-connected blob — only outer boundaries
//! are traced.
//!
//! # Design
//!
//! Only depends on the `image` crate.  No `num`, `nalgebra`, or other heavy
//! dependencies.  Contour extraction uses Moore-Neighbor boundary tracing;
//! polygon approximation uses the standard Ramer-Douglas-Peucker algorithm.

pub mod contour;
pub mod geometry;
pub mod mask;

pub use contour::find_contours;
pub use geometry::{approximate_polygon_dp, arc_length};
pub use mask::{count_foreground, largest_connected_component, rasterize_polygon, ConnectedComponent};
