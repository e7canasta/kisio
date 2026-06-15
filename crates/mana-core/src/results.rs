//! Inference result containers and JSON serialization schemas.
//!
//! Defines the data structures that represent YOLO model outputs:
//! bounding boxes, segmentation polygons, pose keypoints, and the
//! top-level [`Results`] container that ties them together with timing
//! and metadata.
//!
//! The [`AnnotationFile`] struct provides the JSON schema for `--save-json`
//! export, suitable for external evaluation tools and COCO metrics.

use crate::dims::Dims;
use crate::task::Task;
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Per-stage inference timing in milliseconds.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Speed {
    /// Time spent on preprocessing (resize, letterbox, normalize).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preprocess_ms: Option<f64>,
    /// Time spent on model inference (GPU/CPU compute).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inference_ms: Option<f64>,
    /// Time spent on postprocessing (NMS, coordinate transform).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub postprocess_ms: Option<f64>,
}

/// Centred crop applied before letterbox, in original image coordinates.
///
/// This is the "display" crop descriptor — it records the full rectangle
/// for logging, JSON metadata, and overlay drawing.  The actual coordinate
/// transform uses only the top-left `(x, y)` offset stored in
/// [`Transform::crop_offset`](mana_geometry::Transform::crop_offset).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CropRect {
    /// Left edge offset from original image.
    pub x: u32,
    /// Top edge offset from original image.
    pub y: u32,
    /// Crop width in pixels.
    pub w: u32,
    /// Crop height in pixels.
    pub h: u32,
}

impl Speed {
    /// Total wall-clock time across all three stages, if available.
    #[must_use]
    pub fn total_ms(&self) -> Option<f64> {
        let pre = self.preprocess_ms?;
        let inf = self.inference_ms?;
        let post = self.postprocess_ms?;
        Some(pre + inf + post)
    }

    /// All three timing values, defaulting to `0.0` if unset.
    #[must_use]
    pub fn unwrap_or_defaults(&self) -> (f64, f64, f64) {
        (
            self.preprocess_ms.unwrap_or(0.0),
            self.inference_ms.unwrap_or(0.0),
            self.postprocess_ms.unwrap_or(0.0),
        )
    }
}

/// Detection bounding boxes.
///
/// Stored as a dense `[N, >=6]` array where each row is
/// `[x1, y1, x2, y2, confidence, class_id, ...]`.
/// Additional columns beyond column 5 are task-specific
/// (mask coefficients for segment, keypoint data for pose).
#[derive(Debug, Clone)]
pub struct Boxes {
    /// Raw detection array with shape `[num_detections, >=6]`.
    pub data: Array2<f32>,
    /// Original image dimensions `(height, width)`.
    pub orig_shape: Dims,
}

impl Boxes {
    /// Create a new boxes container.
    ///
    /// # Panics
    ///
    /// Panics if `data` has fewer than 6 columns.
    #[must_use]
    pub fn new(data: Array2<f32>, orig_shape: Dims) -> Self {
        assert!(
            data.ncols() >= 6,
            "Boxes::new: expected >=6 columns (xyxy+conf+cls), got {}",
            data.ncols()
        );
        Self { data, orig_shape }
    }

    /// Number of detections.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.nrows()
    }

    /// Returns `true` if there are zero detections.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Accessor for `[x1, y1, x2, y2]` columns.
    #[must_use]
    pub fn xyxy(&self) -> ndarray::ArrayView2<'_, f32> {
        self.data.slice(ndarray::s![.., 0..4])
    }

    /// Confidence scores (column 4).
    #[must_use]
    pub fn conf(&self) -> ndarray::ArrayView1<'_, f32> {
        self.data.column(4)
    }

    /// Class ID indices (column 5).
    #[must_use]
    pub fn cls(&self) -> ndarray::ArrayView1<'_, f32> {
        self.data.column(5)
    }
}

/// A single segmentation polygon with its bounding box.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Polygon {
    /// Contour points as `[(x, y), ...]` in image coordinates.
    pub points: Vec<(f32, f32)>,
    /// Class ID index into the names array.
    pub class: usize,
    /// Detection confidence score.
    pub confidence: f32,
    /// Axis-aligned bounding box enclosing the polygon.
    pub bbox: BboxJson,
}

/// Collection of segmentation polygons for one image.
#[derive(Debug, Clone)]
pub struct Polygons {
    /// Per-instance polygon contours.
    pub items: Vec<Polygon>,
    /// Original image dimensions `(height, width)`.
    pub orig_shape: Dims,
}

impl Polygons {
    /// Create a new polygon collection.
    #[must_use]
    pub fn new(items: Vec<Polygon>, orig_shape: Dims) -> Self {
        Self { items, orig_shape }
    }
}

/// A single skeletal keypoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Keypoint {
    /// X coordinate in image space.
    pub x: f32,
    /// Y coordinate in image space.
    pub y: f32,
    /// Visibility / confidence flag (0 = not visible, 1 = low, 2 = visible).
    pub conf: f32,
}

/// Pose keypoints for all detections in one image.
///
/// Stored as a dense `[N, K*3]` array where each row is
/// `[x1, y1, c1, x2, y2, c2, ...]` for `K` keypoints.
#[derive(Debug, Clone)]
pub struct Keypoints {
    /// Raw keypoint array with shape `[num_detections, num_keypoints*3]`.
    pub data: Array2<f32>,
    /// Original image dimensions `(height, width)`.
    pub orig_shape: Dims,
    /// Number of keypoints per detection (e.g. 17 for COCO).
    pub num_keypoints: usize,
}

impl Keypoints {
    /// Create a new keypoints container.
    ///
    /// # Panics
    ///
    /// Panics if `data.ncols()` is non-zero and does not match `num_keypoints * 3`.
    #[must_use]
    pub fn new(data: Array2<f32>, orig_shape: Dims, num_keypoints: usize) -> Self {
        assert!(
            data.ncols() == 0 || data.ncols() == num_keypoints * 3,
            "Keypoints::new: expected {} columns ({} kpts * 3), got {}",
            num_keypoints * 3,
            num_keypoints,
            data.ncols()
        );
        Self {
            data,
            orig_shape,
            num_keypoints,
        }
    }

    /// Number of detections in the keypoint array.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.nrows()
    }
}

/// Top-level inference result for one image or video frame.
///
/// Contains the original image shape, inference tensor shape, and
/// optional task-specific outputs (boxes, polygons, keypoints).
#[derive(Debug, Clone)]
pub struct Results {
    /// Original image dimensions `(height, width)`.
    pub orig_shape: Dims,
    /// Tensor dimensions after letterboxing `(height, width)`.
    pub inference_shape: Dims,
    /// Detection bounding boxes (all tasks).
    pub boxes: Option<Boxes>,
    /// Segmentation polygons (segment task).
    pub polygons: Option<Polygons>,
    /// Pose keypoints (pose task).
    pub keypoints: Option<Keypoints>,
    /// Per-stage timing information.
    pub speed: Speed,
    /// Shared class ID → class name mapping.
    pub names: Arc<[String]>,
    /// Source file path or stream identifier.
    pub path: String,
    /// Crop region applied before letterbox, if any.
    ///
    /// This carries the full `(x, y, width, height)` for logging, JSON
    /// metadata, and visualisation.  The coordinate mapping back to
    /// original image space is handled by
    /// [`Transform::crop_offset`](mana_geometry::Transform::crop_offset),
    /// which contains just the top-left `(x, y)` offset.
    pub crop_rect: Option<CropRect>,
    /// Results produced by additional inference branches for this frame.
    pub branches: Vec<BranchResults>,
}

/// Independent output from an additional model fed by the same input tensor.
#[derive(Debug, Clone)]
pub struct BranchResults {
    /// Stable branch identifier from the pipeline configuration.
    pub id: String,
    /// Task implemented by the branch.
    pub task: Task,
    /// Model name used by the branch.
    pub model_name: String,
    /// Inference device configured for the branch.
    pub device: String,
    /// Numeric precision configured for the branch.
    pub precision: String,
    /// Task results, kept separate to preserve box/keypoint alignment.
    pub results: Box<Results>,
}

impl Results {
    /// Create a new empty results container.
    #[must_use]
    pub fn new(orig_shape: Dims, path: String, names: Arc<[String]>) -> Self {
        Self {
            orig_shape,
            inference_shape: Dims::new(0, 0),
            boxes: None,
            polygons: None,
            keypoints: None,
            speed: Speed::default(),
            names,
            path,
            crop_rect: None,
            branches: Vec::new(),
        }
    }
}

/// A single detection in JSON annotation output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionJson {
    /// Class ID index.
    pub class: usize,
    /// Human-readable class name.
    pub name: String,
    /// Detection confidence score.
    pub confidence: f32,
    /// Axis-aligned bounding box in image coordinates.
    pub bbox: BboxJson,
    /// Segmentation polygon (segment task only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub polygon: Option<Vec<(f32, f32)>>,
    /// Pose keypoints (pose task only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keypoints: Option<Vec<KeypointJson>>,
}

/// Axis-aligned bounding box in image coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BboxJson {
    /// Left edge (minimum x).
    pub x1: f32,
    /// Top edge (minimum y).
    pub y1: f32,
    /// Right edge (maximum x).
    pub x2: f32,
    /// Bottom edge (maximum y).
    pub y2: f32,
}

/// A single keypoint in JSON annotation output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeypointJson {
    /// X coordinate in image space.
    pub x: f32,
    /// Y coordinate in image space.
    pub y: f32,
    /// Confidence or visibility flag.
    pub confidence: f32,
}

/// Top-level JSON annotation file schema for `--save-json` export.
///
/// One file per image/frame. Compatible with external evaluation
/// tools and COCO metrics converters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnnotationFile {
    /// Branch identifier for auxiliary results; absent for the primary model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub branch_id: Option<String>,
    /// Source image metadata.
    pub image: ImageInfo,
    /// YOLO task type (detect, segment, pose).
    pub task: String,
    /// Model name (e.g. `"yolo26x-seg"`).
    pub model: Option<String>,
    /// Hardware device used for inference (e.g. `"GPU"`).
    pub device: String,
    /// Numeric precision used (`"FP32"` or `"FP16"`).
    pub precision: String,
    /// Per-instance detection list.
    pub detections: Vec<DetectionJson>,
    /// Per-stage timing in milliseconds.
    pub speed: Speed,
    /// Crop region applied before inference, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crop_rect: Option<CropRect>,
    /// Additional model outputs produced from the same frame tensor.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branches: Vec<AnnotationFile>,
}

/// Source image metadata in a JSON annotation file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageInfo {
    /// Relative or absolute path to the source image.
    pub path: String,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
}

/// Format top-5 detections for log output.
///
/// Number of decimal places in `format_detections` confidence display.
const CONF_DECIMALS: usize = 2;

/// Returns e.g. `"person(0.92) chair(0.85) tv(0.78)"`
/// or `"(no detections)"` when boxes is `None`.
#[must_use]
pub fn format_detections(results: &Results) -> String {
    let Some(ref boxes) = results.boxes else {
        return "(none)".into();
    };
    if boxes.is_empty() {
        return "(no detections)".into();
    }
    let cls = boxes.cls();
    let conf = boxes.conf();
    let mut idxs: Vec<usize> = (0..boxes.len()).collect();
    idxs.sort_by(|&a, &b| {
        conf[b]
            .partial_cmp(&conf[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idxs.iter()
        .take(5)
        .map(|&i| {
            let name = results
                .names
                .get(cls[i] as usize)
                .map_or("?", String::as_str);
            format!("{name}({:.prec$})", conf[i], prec = CONF_DECIMALS)
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Build a JSON annotation string for a single detection result.
///
/// `precision_str` is typically `"FP16"` or `"FP32"`.
#[must_use]
pub fn build_annotation_json(
    results: &Results,
    task_str: &str,
    model_name: &str,
    device: &str,
    precision_str: &str,
) -> String {
    let annotation = build_annotation(results, None, task_str, model_name, device, precision_str);
    serde_json::to_string_pretty(&annotation).unwrap_or_default()
}

fn build_annotation(
    results: &Results,
    branch_id: Option<String>,
    task_str: &str,
    model_name: &str,
    device: &str,
    precision_str: &str,
) -> AnnotationFile {
    let detections: Vec<DetectionJson> = match &results.boxes {
        Some(boxes) => (0..boxes.len())
            .map(|i| {
                let cls = boxes.cls()[i] as usize;
                let name = results.names.get(cls).cloned().unwrap_or_default();
                let poly = results
                    .polygons
                    .as_ref()
                    .and_then(|p| p.items.get(i).map(|poly| poly.points.clone()));
                let kpts = results.keypoints.as_ref().map(|kpts| {
                    let nk = kpts.num_keypoints;
                    (0..nk)
                        .map(|k| {
                            let off = k * 3;
                            KeypointJson {
                                x: kpts.data[[i, off]],
                                y: kpts.data[[i, off + 1]],
                                confidence: kpts.data[[i, off + 2]],
                            }
                        })
                        .collect()
                });
                DetectionJson {
                    class: cls,
                    name,
                    confidence: boxes.conf()[i],
                    bbox: BboxJson {
                        x1: boxes.xyxy()[[i, 0]],
                        y1: boxes.xyxy()[[i, 1]],
                        x2: boxes.xyxy()[[i, 2]],
                        y2: boxes.xyxy()[[i, 3]],
                    },
                    polygon: poly,
                    keypoints: kpts,
                }
            })
            .collect(),
        None => Vec::new(),
    };

    let branches = results
        .branches
        .iter()
        .map(|branch| {
            build_annotation(
                &branch.results,
                Some(branch.id.clone()),
                branch.task.as_str(),
                &branch.model_name,
                &branch.device,
                &branch.precision,
            )
        })
        .collect();

    AnnotationFile {
        branch_id,
        image: ImageInfo {
            path: results.path.clone(),
            width: results.orig_shape.w,
            height: results.orig_shape.h,
        },
        task: task_str.to_string(),
        model: Some(model_name.to_string()),
        device: device.to_string(),
        precision: precision_str.to_string(),
        detections,
        speed: results.speed.clone(),
        crop_rect: results.crop_rect,
        branches,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use std::sync::Arc;

    fn make_names() -> Arc<[String]> {
        vec!["person".into(), "car".into(), "dog".into()].into()
    }

    fn make_results(
        boxes: Option<Boxes>,
        polygons: Option<Polygons>,
        keypoints: Option<Keypoints>,
    ) -> Results {
        Results {
            orig_shape: Dims::new(480, 640),
            inference_shape: Dims::new(640, 640),
            boxes,
            polygons,
            keypoints,
            speed: Speed::default(),
            names: make_names(),
            path: "test.jpg".into(),
            crop_rect: None,
            branches: Vec::new(),
        }
    }

    #[test]
    fn format_summary_no_detections() {
        assert_eq!(format_detections(&make_results(None, None, None)), "(none)");
    }

    #[test]
    fn format_summary_boxes() {
        let data = Array2::from_shape_vec(
            (2, 6),
            vec![
                10.0, 20.0, 100.0, 200.0, 0.9, 0.0, 50.0, 60.0, 150.0, 250.0, 0.8, 1.0,
            ],
        )
        .unwrap();
        let boxes = Boxes::new(data, Dims::new(480, 640));
        let r = make_results(Some(boxes), None, None);
        let s = format_detections(&r);
        assert!(s.contains("person(0.90) car(0.80)"), "got: {s}");
    }

    #[test]
    fn format_summary_polygons() {
        let poly = Polygons::new(
            vec![Polygon {
                points: vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)],
                class: 0,
                confidence: 0.9,
                bbox: BboxJson {
                    x1: 0.0,
                    y1: 0.0,
                    x2: 10.0,
                    y2: 10.0,
                },
            }],
            Dims::new(480, 640),
        );
        let r = make_results(None, Some(poly), None);
        assert_eq!(format_detections(&r), "(none)");
    }

    #[test]
    fn format_summary_keypoints() {
        let kpts = Keypoints::new(Array2::zeros((1, 6)), Dims::new(480, 640), 2);
        let r = make_results(None, None, Some(kpts));
        assert_eq!(format_detections(&r), "(none)");
    }

    #[test]
    fn annotation_json_includes_independent_pose_branch() {
        let mut primary = make_results(None, None, None);
        let mut branch_results = make_results(
            Some(Boxes::new(
                Array2::from_shape_vec((1, 6), vec![10.0, 20.0, 110.0, 220.0, 0.85, 0.0]).unwrap(),
                Dims::new(480, 640),
            )),
            None,
            Some(Keypoints::new(
                Array2::from_shape_fn((1, 17 * 3), |(_, col)| col as f32),
                Dims::new(480, 640),
                17,
            )),
        );
        branch_results.path = primary.path.clone();
        primary.branches.push(BranchResults {
            id: "pose".into(),
            task: Task::Pose,
            model_name: "yolo26s-pose".into(),
            device: "GPU".into(),
            precision: "FP16".into(),
            results: Box::new(branch_results),
        });

        let json = build_annotation_json(&primary, "segment", "yolo11x-seg", "GPU", "FP16");
        let annotation: AnnotationFile = serde_json::from_str(&json).unwrap();

        assert_eq!(annotation.branch_id, None);
        assert_eq!(annotation.task, "segment");
        assert_eq!(annotation.branches.len(), 1);
        let branch = &annotation.branches[0];
        assert_eq!(branch.branch_id.as_deref(), Some("pose"));
        assert_eq!(branch.task, "pose");
        assert_eq!(branch.model.as_deref(), Some("yolo26s-pose"));
        assert_eq!(branch.detections.len(), 1);
        let keypoints = branch.detections[0].keypoints.as_ref().unwrap();
        assert_eq!(keypoints.len(), 17);
        assert_eq!(keypoints[16].confidence, 50.0);
    }
}
