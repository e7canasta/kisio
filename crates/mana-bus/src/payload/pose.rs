//! Pose payload - boxes and 17 COCO keypoints for one frame.

/// Number of COCO keypoints carried for every pose.
pub const COCO_KEYPOINTS: usize = 17;

/// Maximum poses carried in a single [`PoseMsg`].
pub const MAX_POSES: usize = 256;

/// One COCO keypoint in original-frame coordinates.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PoseKeypoint {
    /// X coordinate in original-frame pixels.
    pub x: f32,
    /// Y coordinate in original-frame pixels.
    pub y: f32,
    /// Model keypoint confidence. Low-confidence values are retained.
    pub confidence: f32,
}

/// One detected person and its COCO keypoints.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PoseDetection {
    /// Class index.
    pub class_id: u16,
    /// Padding for natural alignment of the f32 fields below.
    pub _pad: [u8; 2],
    /// Detection confidence in `[0, 1]`.
    pub confidence: f32,
    /// Bounding box `[x1, y1, x2, y2]` in original-frame pixels.
    pub bbox: [f32; 4],
    /// Keypoints in canonical COCO order.
    pub keypoints: [PoseKeypoint; COCO_KEYPOINTS],
}

/// All poses produced for one frame.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PoseMsg {
    /// Wire format version of this struct.
    pub schema_version: u32,
    /// Source frame index from the pipeline.
    pub frame_index: u32,
    /// Nanoseconds since UNIX epoch when the message was assembled.
    pub timestamp_ns: u64,
    /// Original frame width.
    pub frame_w: u32,
    /// Original frame height.
    pub frame_h: u32,
    /// Number of valid entries in [`Self::poses`].
    pub count: u32,
    /// Padding to keep `poses` aligned.
    pub _pad: u32,
    /// Pose slots; the first [`Self::count`] are valid.
    pub poses: [PoseDetection; MAX_POSES],
}

impl Default for PoseMsg {
    fn default() -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            frame_index: 0,
            timestamp_ns: 0,
            frame_w: 0,
            frame_h: 0,
            count: 0,
            _pad: 0,
            poses: [PoseDetection::default(); MAX_POSES],
        }
    }
}

impl PoseMsg {
    /// Wire format version. Bump when the layout changes.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Valid slice of poses.
    #[must_use]
    pub fn as_slice(&self) -> &[PoseDetection] {
        &self.poses[..(self.count as usize).min(MAX_POSES)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_empty_schema_v1() {
        let msg = PoseMsg::default();
        assert_eq!(msg.schema_version, 1);
        assert!(msg.as_slice().is_empty());
    }
}
