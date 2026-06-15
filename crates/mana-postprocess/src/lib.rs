#![warn(missing_docs)]

//! Post-processing for YOLO model outputs.
//!
//! Dispatches by task type to extract bounding boxes, segmentation polygons,
//! and pose keypoints from raw model output tensors.  Uses per-class NMS
//! from `mana_geometry` and contour extraction from `mana_image`.

mod detect;
mod extract;
mod mask;
mod pose;
mod segment;
mod shape;

use mana_core::results::Results;
use mana_core::task::Task;
use mana_core::Dims;
use mana_core::NmsParams;
use mana_geometry::Transform;
use std::sync::Arc;

pub use mask::{combine_proto_logits, decode_inference_mask, decode_original_mask, ProtoTensor};

/// Coordinate and resolution context shared by mask-decoding operations.
///
/// Bundles the letterbox [`Transform`] and inference-space dimensions into a
/// single `Copy` value object.  Functions that only need the spatial
/// mapping (like [`decode_inference_mask`] and [`decode_original_mask`])
/// take this instead of the full [`PostprocessInput`], making their bounded
/// context explicit.
#[derive(Debug, Clone, Copy)]
pub struct SpatialContext {
    /// Letterbox coordinate transform (inference ↔ original).
    pub transform: Transform,
    /// Inference tensor dimensions `(height, width)` after letterboxing.
    pub inference_shape: Dims,
}

impl SpatialContext {
    /// Create a new spatial context.
    #[must_use]
    pub const fn new(transform: Transform, inference_shape: Dims) -> Self {
        Self { transform, inference_shape }
    }
}

impl From<&PostprocessInput> for SpatialContext {
    fn from(input: &PostprocessInput) -> Self {
        Self {
            transform: input.transform,
            inference_shape: input.inference_shape,
        }
    }
}

/// One raw detection candidate extracted from the model output.
///
/// Shared by detect, segment, and pose paths.  Task-specific extra data
/// is stored inline — the empty-`Vec` overhead is negligible for the
/// typical 0–300 candidate count.
#[derive(Debug, Clone)]
pub(crate) struct Detection {
    /// Corner-form bounding box in letterboxed inference space.
    pub inference_bbox: [f32; 4],
    /// Corner-form bounding box in original-image space.
    pub bbox: [f32; 4],
    /// Detection confidence score.
    pub score: f32,
    /// Class index.
    pub class: usize,
    /// Mask coefficients (segment task).  Empty for detect and pose.
    pub mask_coeffs: Vec<f32>,
    /// Keypoint triplets `(x, y, confidence)`.  Empty for detect and segment.
    pub keypoints: Vec<[f32; 3]>,
}

impl Detection {
    fn new(inference_bbox: [f32; 4], bbox: [f32; 4], score: f32, class: usize) -> Self {
        Self {
            inference_bbox,
            bbox,
            score,
            class,
            mask_coeffs: Vec::new(),
            keypoints: Vec::new(),
        }
    }

    fn as_nms_tuple(&self) -> ([f32; 4], f32, usize) {
        (self.bbox, self.score, self.class)
    }
}

/// Bundled inputs for [`postprocess`].
#[derive(Debug, Clone)]
pub struct PostprocessInput {
    /// Flat f32 model output tensor data.
    pub output: Vec<f32>,
    /// Dimensions of the output tensor (e.g. `[1, 84, 8400]`).
    pub output_shape: Vec<usize>,
    /// YOLO task type.
    pub task: Task,
    /// Model emits decoded end-to-end rows instead of the classic YOLO head.
    pub end2end: bool,
    /// `(num_keypoints, dims_per_kpt)` for pose models.
    pub kpt_shape: Option<(usize, usize)>,
    /// Number of mask coefficients for segment models.
    pub nm: Option<usize>,
    /// Proto tensor flat data for segment models.
    pub protos_data: Option<Vec<f32>>,
    /// Proto tensor shape `[1, nm, mh, mw]`.
    pub protos_shape: Option<Vec<usize>>,
    /// Coordinate transform for mapping inference boxes → original image space.
    pub transform: Transform,
    /// Inference tensor dimensions `(height, width)` after letterboxing.
    pub inference_shape: Dims,
    /// Confidence / IoU / max-det thresholds.
    pub nms: NmsParams,
    /// Class ID → class name mapping.
    pub names: Arc<[String]>,
    /// Source image path.
    pub path: String,
}

impl PostprocessInput {
    /// Minimal valid input for unit tests.
    ///
    /// Uses identity transform, default NMS, and one-element class name array.
    /// Callers override specific fields as needed.
    #[must_use]
    pub fn for_test(task: Task) -> Self {
        Self {
            output: Vec::new(),
            output_shape: vec![1, 0, 0],
            task,
            end2end: false,
            kpt_shape: None,
            nm: None,
            protos_data: None,
            protos_shape: None,
            transform: Transform::identity(Dims::new(640, 640)),
            inference_shape: Dims::new(640, 640),
            nms: NmsParams::default(),
            names: Arc::from(vec!["object".into()]),
            path: "test".into(),
        }
    }

    /// Return a [`SpatialContext`] view of the coordinate and resolution data.
    #[must_use]
    pub fn spatial(&self) -> SpatialContext {
        SpatialContext {
            transform: self.transform,
            inference_shape: self.inference_shape,
        }
    }
}

/// Post-process raw model output into structured Results.
///
/// Handles all three task types (detect, segment, pose) via task-specific
/// subroutines.  The output coordinate space is the original image.
#[must_use]
pub fn postprocess(input: PostprocessInput) -> Results {
    let path = input.path.clone();
    let names = input.names.clone();
    let mut results = Results::new(
        input.transform.orig_shape,
        path,
        names,
    );

    if input.output.is_empty() {
        tracing::warn!("postprocess: empty output tensor");
        return results;
    }

    match input.task {
        Task::Detect => {
            let boxes = detect::postprocess_detect(&input);
            results.boxes = boxes;
        }
        Task::Segment => {
            let (boxes, polygons) = segment::postprocess_segment(&input);
            results.boxes = boxes;
            results.polygons = polygons;
        }
        Task::Pose => {
            let (boxes, keypoints) = pose::postprocess_pose(&input);
            results.boxes = boxes;
            results.keypoints = keypoints;
        }
    }

    if results.boxes.is_none()
        && results.polygons.is_none()
        && results.keypoints.is_none()
    {
        tracing::warn!("postprocess: no detections for {}", results.path);
    }

    results
}
