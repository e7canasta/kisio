//! Component traits: swappable pipeline stages.
//!
//! Each trait is a single pipeline stage. Implementations live in
//! this crate and wrap existing mana-* components.

use image::DynamicImage;
use mana_core::{ManaError, ModelMetadata, Results};
use mana_io::SourceMeta;
use mana_postprocess::PostprocessInput;
use mana_preprocess::PreprocessResult;

/// Metadata for a single decoded frame.
#[derive(Debug, Clone)]
pub struct FrameMeta {
    /// Human-readable path.
    pub path: String,
    /// Zero-based frame index.
    pub index: u32,
    /// Total frames if known.
    pub total_frames: Option<usize>,
    /// Frames per second if source is video.
    pub fps: Option<f32>,
}

/// A decoded frame with metadata.
#[derive(Debug, Clone)]
pub struct Frame {
    /// Pixel data.
    pub image: DynamicImage,
    /// Source path, index, frame count, fps.
    pub meta: FrameMeta,
}

impl From<SourceMeta> for FrameMeta {
    fn from(sm: SourceMeta) -> Self {
        Self {
            path: sm.path,
            index: sm.index,
            total_frames: sm.total_frames,
            fps: sm.fps,
        }
    }
}

/// Yields decoded frames from any source (image, directory, video, stream).
pub trait FrameSource {
    /// Return the next frame, or `None` when exhausted.
    fn next_frame(&mut self) -> Result<Option<Frame>, ManaError>;

    /// Total number of frames, if known ahead of time.
    fn total_frames(&self) -> Option<usize> {
        None
    }

    /// Frames per second for video sources.
    fn fps(&self) -> Option<f32> {
        None
    }
}

/// Raw tensors produced by an inference engine.
#[derive(Debug, Clone)]
pub struct InferOutput {
    /// Raw f32 data per output tensor. Index 0 = detections, 1 = protos.
    pub tensors: Vec<Vec<f32>>,
    /// Shape per output tensor. E.g. `[1, 116, 8400]` for detections.
    pub shapes: Vec<Vec<usize>>,
}

/// Runs model inference on a preprocessed f32 tensor.
pub trait InferBackend: Send {
    /// Preprocess an image into an NCHW tensor ready for inference.
    ///
    /// The returned [`PreprocessResult`] owns the tensor data and the
    /// coordinate transform — no copy occurs.  The default implementation
    /// delegates to [`mana_preprocess::preprocess`] using this backend's
    /// [`metadata`](InferBackend::metadata) `imgsz`.
    fn preprocess(&self, image: &DynamicImage) -> Result<PreprocessResult, ManaError> {
        let imgsz = self.metadata().imgsz;
        Ok(mana_preprocess::preprocess(image, imgsz))
    }

    /// Run inference. The input is a flat `[1*3*H*W]` f32 NCHW tensor.
    fn infer(&mut self, input_tensor: &[f32]) -> Result<InferOutput, ManaError>;

    /// Model metadata (task, class names, imgsz, etc.).
    fn metadata(&self) -> &ModelMetadata;
}

/// Post-processes raw inference output into detections.
pub trait Postprocessor: Send {
    /// Run postprocessing (NMS, mask decode, keypoint extraction).
    fn process(&self, input: PostprocessInput) -> Results;
}

/// Annotates a frame with detection results.
pub trait Annotator {
    /// Draw boxes, polygons, and keypoints onto the image.
    fn draw(&mut self, image: &mut DynamicImage, results: &Results);

    /// Enable or disable polygon outline drawing.
    ///
    /// Custom annotators that don't draw polygons may ignore this.
    fn set_draw_polygons(&mut self, _enabled: bool) {}
}

// ── trait-object impls for dynamic dispatch ───────────────────────

impl InferBackend for Box<dyn InferBackend> {
    fn preprocess(&self, image: &DynamicImage) -> Result<PreprocessResult, ManaError> {
        self.as_ref().preprocess(image)
    }
    fn infer(&mut self, input_tensor: &[f32]) -> Result<InferOutput, ManaError> {
        self.as_mut().infer(input_tensor)
    }
    fn metadata(&self) -> &ModelMetadata {
        self.as_ref().metadata()
    }
}

impl Postprocessor for Box<dyn Postprocessor> {
    fn process(&self, input: PostprocessInput) -> Results {
        self.as_ref().process(input)
    }
}

impl Annotator for Box<dyn Annotator> {
    fn draw(&mut self, image: &mut DynamicImage, results: &Results) {
        self.as_mut().draw(image, results)
    }
    fn set_draw_polygons(&mut self, enabled: bool) {
        self.as_mut().set_draw_polygons(enabled)
    }
}
