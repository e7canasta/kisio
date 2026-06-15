//! Pipeline configuration — deserializable from TOML.

use serde::{Deserialize, Serialize};

/// Top-level pipeline configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineConfig {
    /// Where frames come from.
    pub source: SourceConfig,
    /// Model name, directory, precision.
    pub model: ModelConfig,
    /// Inference backend + device.
    pub inference: BackendConfig,
    /// Additional model branches fed by the same preprocessed tensor.
    #[serde(default)]
    pub branches: Vec<BranchConfig>,
    /// Preprocessing strategy.
    #[serde(default)]
    pub preprocess: PreprocessConfig,
    /// Postprocessing thresholds.
    #[serde(default)]
    pub postprocess: PostprocessConfig,
    /// Output options.
    #[serde(default)]
    pub output: OutputConfig,
}

/// Where frames come from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceConfig {
    /// Source type: "image", "directory", "video", "video-vaapi", "rtsp"
    #[serde(rename = "type")]
    pub source_type: String,
    /// Path to image, directory, or video file. Optional for RTSP sources.
    #[serde(default)]
    pub path: Option<String>,
}

/// Model selection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Model name in the registry (e.g. "yolo11x-seg")
    pub name: String,
    /// Path to models directory.
    pub dir: String,
    /// Precision: "fp16" or "fp32"
    #[serde(default = "default_precision")]
    pub precision: String,
}

/// Inference backend + device selection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendConfig {
    /// Backend: "openvino" (future: "onnx")
    #[serde(default = "default_backend")]
    pub backend: String,
    /// Device: "cpu", "gpu", "auto"
    #[serde(default = "default_device")]
    pub device: String,
}

/// Additional model branch sharing the primary ROI and tensor.
///
/// Each branch has independent model version, precision, backend, device and
/// postprocess thresholds. The shared-preprocess path only requires that the
/// branch model input size matches the primary model input size.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchConfig {
    /// Stable identifier used in logs and JSON (e.g. `"pose"`).
    pub id: String,
    /// Model selection for this branch.
    pub model: ModelConfig,
    /// Backend and device for this branch.
    pub inference: BackendConfig,
    /// Independent postprocessing thresholds.
    #[serde(default)]
    pub postprocess: PostprocessConfig,
}

/// Preprocessing strategy — CPU (Rust resize/normalize) or GPU (OpenVINO PrePostProcessor).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreprocessConfig {
    /// Device: "cpu" (resize+normalize in Rust) or "gpu" (PrePostProcessor on device).
    #[serde(default = "default_preprocess_device")]
    pub on_device: String,
    /// Resize mode: "letterbox" or "stretch".
    #[serde(default = "default_preprocess_resize")]
    pub resize: String,
    /// Optional centred crop applied before letterbox.
    #[serde(default)]
    pub crop: Option<CropConfig>,
}

/// Centred crop applied before letterbox/resize.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CropConfig {
    /// Aspect ratio as `[width, height]`. E.g. `[1, 1]` for a square crop.
    /// The largest centred rectangle with this aspect ratio is used.
    pub aspect: [u32; 2],
}

/// Postprocessing thresholds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostprocessConfig {
    /// Confidence threshold (0.0–1.0)
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    /// IoU threshold for NMS (0.0–1.0)
    #[serde(default = "default_iou")]
    pub iou: f32,
    /// Maximum detections per image.
    #[serde(default = "default_max_det")]
    pub max_det: usize,
}

/// Output options.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OutputConfig {
    /// Save annotated frames.
    #[serde(default)]
    pub save: bool,
    /// Save JSON annotations.
    #[serde(default)]
    pub save_json: bool,
    /// Output base directory.
    #[serde(default = "default_output_dir")]
    pub dir: String,
    /// Draw polygon outlines (segment task).
    #[serde(default = "default_draw_polygons")]
    pub draw_polygons: bool,
}

fn default_precision() -> String {
    "fp16".into()
}

fn default_backend() -> String {
    "openvino".into()
}

fn default_device() -> String {
    "cpu".into()
}

fn default_preprocess_device() -> String {
    "cpu".into()
}

fn default_preprocess_resize() -> String {
    "letterbox".into()
}

fn default_confidence() -> f32 {
    0.25
}

fn default_iou() -> f32 {
    0.7
}

fn default_max_det() -> usize {
    300
}

fn default_output_dir() -> String {
    "outputs/run".into()
}

fn default_draw_polygons() -> bool {
    true
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            on_device: default_preprocess_device(),
            resize: default_preprocess_resize(),
            crop: None,
        }
    }
}

impl Default for PostprocessConfig {
    fn default() -> Self {
        Self {
            confidence: default_confidence(),
            iou: default_iou(),
            max_det: default_max_det(),
        }
    }
}

impl PipelineConfig {
    /// Load and parse a TOML file.
    pub fn from_file(path: &std::path::Path) -> Result<Self, mana_core::ManaError> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| mana_core::ManaError::io(format!("read {path:?}: {e}")))?;
        toml::from_str(&content)
            .map_err(|e| mana_core::ManaError::config(format!("parse {path:?}: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_shared_input_branch() {
        let config: PipelineConfig = toml::from_str(
            r#"
            [source]
            type = "image"
            path = "frame.jpg"

            [model]
            name = "segment"
            dir = "models"

            [inference]
            backend = "openvino"
            device = "gpu"

            [[branches]]
            id = "pose"

            [branches.model]
            name = "yolo11s-pose"
            dir = "models"
            precision = "fp16"

            [branches.inference]
            backend = "openvino"
            device = "cpu"
            "#,
        )
        .unwrap();

        assert_eq!(config.branches.len(), 1);
        assert_eq!(config.branches[0].id, "pose");
        assert_eq!(config.inference.device, "gpu");
        assert_eq!(config.branches[0].model.name, "yolo11s-pose");
        assert_eq!(config.branches[0].model.precision, "fp16");
        assert_eq!(config.branches[0].inference.backend, "openvino");
        assert_eq!(config.branches[0].inference.device, "cpu");
    }
}
