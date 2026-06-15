//! Detection payload — post-NMS bounding boxes for one frame.

/// Maximum detections carried in a single [`DetectionMsg`].
///
/// 256 covers typical YOLO `max_det` defaults (300 is the high end, we
/// truncate above that with a warning event).
pub const MAX_DETECTIONS: usize = 256;

/// One detection in image-space coordinates (post-NMS, mapped back from
/// inference space via the engine's `Transform`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Detection {
    /// Class index.
    pub class_id: u16,
    /// Padding for natural alignment of the f32 fields below.
    pub _pad: [u8; 2],
    /// Confidence score in `[0, 1]`.
    pub confidence: f32,
    /// xyxy bbox in image coords.
    pub bbox: [f32; 4],
}

/// All detections produced by one frame.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DetectionMsg {
    /// Wire format version of this struct.
    pub schema_version: u32,
    /// Source frame index from the pipeline.
    pub frame_index: u32,
    /// Nanoseconds since unix epoch when this frame was assembled.
    pub timestamp_ns: u64,
    /// Original frame width.
    pub frame_w: u32,
    /// Original frame height.
    pub frame_h: u32,
    /// Number of valid detections in [`Self::detections`].
    pub count: u32,
    /// Padding to keep `detections` aligned.
    pub _pad: u32,
    /// Detection slots — first [`Self::count`] are valid.
    pub detections: [Detection; MAX_DETECTIONS],
}

impl Default for DetectionMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            frame_index: 0,
            timestamp_ns: 0,
            frame_w: 0,
            frame_h: 0,
            count: 0,
            _pad: 0,
            detections: [Detection::default(); MAX_DETECTIONS],
        }
    }
}

impl DetectionMsg {
    /// Wire format version. Bump when the layout changes.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Valid slice of detections (`&self.detections[..self.count]`).
    pub fn as_slice(&self) -> &[Detection] {
        &self.detections[..self.count as usize]
    }
}
