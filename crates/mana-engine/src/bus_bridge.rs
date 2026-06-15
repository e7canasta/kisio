//! Bridge between [`mana_core::Results`] / [`crate::traits::Frame`] and
//! bus payload types.
//!
//! Lives behind the `bus` feature so the engine has no dep on
//! `mana_bus` when bus integration is off.  Heavier conversions for
//! `bus-frames` and `bus-crops` are gated further so they only compile
//! when those features are enabled.

#![cfg(feature = "bus")]

use mana_bus::payload::{Detection, DetectionMsg, MAX_DETECTIONS};
use mana_core::Results;

#[cfg(feature = "bus-poses")]
use mana_bus::payload::{PoseDetection, PoseKeypoint, PoseMsg, COCO_KEYPOINTS, MAX_POSES};

#[cfg(feature = "bus-segments")]
use mana_bus::payload::SegmentMsg;

#[cfg(feature = "bus-frames")]
use mana_bus::payload::{PixelFormat, FRAME_MAX_BYTES, FRAME_MAX_H, FRAME_MAX_W};

#[cfg(feature = "bus-crops")]
use mana_bus::payload::{CropMeta, CROP_BYTES, CROP_H, CROP_W, MAX_CROPS};

#[cfg(any(feature = "bus-frames", feature = "bus-crops"))]
use crate::traits::Frame;

/// Convert engine [`Results`] into a fixed-size [`DetectionMsg`] suitable
/// for `mana/detections/{node_id}`.
///
/// Truncates above [`MAX_DETECTIONS`] — callers can detect truncation by
/// checking `msg.count == MAX_DETECTIONS`.  The engine's `max_det` cap
/// already bounds counts before this conversion.
pub fn results_to_detection_msg(results: &Results, frame_index: u32) -> DetectionMsg {
    let mut msg = DetectionMsg::default();
    msg.frame_index = frame_index;
    msg.frame_w = results.orig_shape.w as u32;
    msg.frame_h = results.orig_shape.h as u32;
    msg.timestamp_ns = now_ns();

    let Some(boxes) = results.boxes.as_ref() else {
        return msg;
    };
    let n = boxes.len().min(MAX_DETECTIONS);
    for i in 0..n {
        let row = boxes.data.row(i);
        msg.detections[i] = Detection {
            class_id: row[5] as u16,
            _pad: [0; 2],
            confidence: row[4],
            bbox: [row[0], row[1], row[2], row[3]],
        };
    }
    msg.count = n as u32;
    msg
}

/// Convert pose [`Results`] into a fixed-size [`PoseMsg`].
///
/// Boxes and keypoints are kept index-aligned and truncated to [`MAX_POSES`].
/// A non-COCO keypoint shape produces an empty message rather than a partial
/// wire payload.
#[cfg(feature = "bus-poses")]
pub fn results_to_pose_msg(results: &Results, frame_index: u32) -> PoseMsg {
    let mut msg = PoseMsg::default();
    msg.frame_index = frame_index;
    msg.frame_w = results.orig_shape.w;
    msg.frame_h = results.orig_shape.h;
    msg.timestamp_ns = now_ns();

    let (Some(boxes), Some(keypoints)) = (&results.boxes, &results.keypoints) else {
        return msg;
    };
    if keypoints.num_keypoints != COCO_KEYPOINTS {
        tracing::warn!(
            actual = keypoints.num_keypoints,
            expected = COCO_KEYPOINTS,
            "pose bus only supports COCO keypoints"
        );
        return msg;
    }

    let n = boxes.len().min(keypoints.len()).min(MAX_POSES);
    for i in 0..n {
        let bbox = boxes.data.row(i);
        let mut pose = PoseDetection {
            class_id: bbox[5] as u16,
            _pad: [0; 2],
            confidence: bbox[4],
            bbox: [bbox[0], bbox[1], bbox[2], bbox[3]],
            ..PoseDetection::default()
        };
        for k in 0..COCO_KEYPOINTS {
            let off = k * 3;
            pose.keypoints[k] = PoseKeypoint {
                x: keypoints.data[[i, off]],
                y: keypoints.data[[i, off + 1]],
                confidence: keypoints.data[[i, off + 2]],
            };
        }
        msg.poses[i] = pose;
    }
    msg.count = n as u32;
    msg
}

/// Convert segmentation [`Results`] into a fixed-size [`SegmentMsg`].
///
/// Segment instances and polygon points are truncated to the wire caps while
/// keeping the message valid.  A frame with no polygons still produces a
/// `count = 0` message carrying frame metadata.
#[cfg(feature = "bus-segments")]
pub fn results_to_segment_msg(results: &Results, frame_index: u32) -> SegmentMsg {
    let mut msg = SegmentMsg::default();
    msg.frame_index = frame_index;
    msg.frame_w = results.orig_shape.w;
    msg.frame_h = results.orig_shape.h;
    msg.timestamp_ns = now_ns();

    let Some(polygons) = results.polygons.as_ref() else {
        return msg;
    };

    for polygon in &polygons.items {
        let class_id = polygon.class.min(u16::MAX as usize) as u16;
        let class_name = results
            .names
            .get(polygon.class)
            .map_or_else(|| format!("class_{}", polygon.class), Clone::clone);
        if !msg.push_segment(
            class_id,
            &class_name,
            polygon.confidence,
            [
                polygon.bbox.x1,
                polygon.bbox.y1,
                polygon.bbox.x2,
                polygon.bbox.y2,
            ],
            &polygon.points,
        ) {
            tracing::warn!(
                actual = polygons.items.len(),
                cap = mana_bus::payload::MAX_SEGMENTS,
                "segment message truncated"
            );
            break;
        }
    }

    msg
}

/// Engine-side job carrying raw RGB8 frame bytes on the heap.  Sent over
/// a bounded `mpsc::sync_channel` to the publisher worker, which copies
/// `bytes` into the SHM slot via `loan_uninit` — avoiding any stack copy
/// of the 6 MB `FrameMsg`.
#[cfg(feature = "bus-frames")]
pub struct FrameJob {
    /// Pipeline frame index.
    pub frame_index: u32,
    /// Capture timestamp in nanoseconds since UNIX epoch.
    pub timestamp_ns: u64,
    /// Frame width in pixels.
    pub w: u32,
    /// Frame height in pixels.
    pub h: u32,
    /// Pixel layout as a [`PixelFormat`] discriminant.
    pub pixel_format: u8,
    /// Raw pixel bytes — `w * h * 3` for RGB8.
    pub bytes: Vec<u8>,
}

/// Materialise the decoded image into a [`FrameJob`].  Performs one
/// `DynamicImage::to_rgb8()` heap allocation; the resulting `Vec<u8>` is
/// handed off to the publisher worker by move.
#[cfg(feature = "bus-frames")]
pub fn frame_to_frame_job(frame: &Frame) -> FrameJob {
    let rgb = frame.image.to_rgb8();
    let (w, h) = (rgb.width(), rgb.height());
    let mut bytes = rgb.into_raw();
    if bytes.len() > FRAME_MAX_BYTES {
        tracing::warn!(
            actual = bytes.len(),
            max = FRAME_MAX_BYTES,
            w,
            h,
            "frame larger than FRAME_MAX_BYTES, truncating"
        );
        bytes.truncate(FRAME_MAX_BYTES);
    }
    FrameJob {
        frame_index: frame.meta.index,
        timestamp_ns: now_ns(),
        w: w.min(FRAME_MAX_W),
        h: h.min(FRAME_MAX_H),
        pixel_format: PixelFormat::Rgb8 as u8,
        bytes,
    }
}

/// Engine-side job carrying per-detection ROI crops on the heap.
#[cfg(feature = "bus-crops")]
pub struct CropBatchJob {
    /// Pipeline frame index.
    pub frame_index: u32,
    /// Capture timestamp in nanoseconds since UNIX epoch.
    pub timestamp_ns: u64,
    /// Source frame width.
    pub frame_w: u32,
    /// Source frame height.
    pub frame_h: u32,
    /// Per-crop metadata (length matches `bytes.len() / CROP_BYTES`).
    pub metas: Vec<CropMeta>,
    /// Concatenated RGB8 bytes — crop `i` lives at `bytes[i*CROP_BYTES..]`.
    pub bytes: Vec<u8>,
}

/// Extract up to [`MAX_CROPS`] per-detection crops from the original
/// frame, resize each to the canonical [`CROP_W`]×[`CROP_H`] RGB8, and
/// hand the result off as a [`CropBatchJob`].
///
/// Uses [`image::imageops::FilterType::Triangle`] for the resize — ~3×
/// faster than Lanczos3 and visually sufficient for downstream
/// classifiers on edge hardware.
#[cfg(feature = "bus-crops")]
pub fn results_to_crop_batch_job(frame: &Frame, results: &Results) -> CropBatchJob {
    let mut metas: Vec<CropMeta> = Vec::with_capacity(MAX_CROPS);
    let mut bytes: Vec<u8> = Vec::with_capacity(MAX_CROPS * CROP_BYTES);

    if let Some(boxes) = results.boxes.as_ref() {
        let img_w = frame.image.width();
        let img_h = frame.image.height();
        let total = boxes.len();
        let n = total.min(MAX_CROPS);

        for i in 0..n {
            let row = boxes.data.row(i);
            let (x1, y1, x2, y2) = (row[0], row[1], row[2], row[3]);
            let conf = row[4];
            let cls = row[5] as u16;

            let x = x1.max(0.0).floor() as u32;
            let y = y1.max(0.0).floor() as u32;
            let x2c = (x2.max(0.0).ceil() as u32).min(img_w);
            let y2c = (y2.max(0.0).ceil() as u32).min(img_h);
            let cw = x2c
                .saturating_sub(x)
                .max(1)
                .min(img_w.saturating_sub(x).max(1));
            let ch = y2c
                .saturating_sub(y)
                .max(1)
                .min(img_h.saturating_sub(y).max(1));

            let cropped = frame.image.crop_imm(x, y, cw, ch);
            let resized =
                cropped.resize_exact(CROP_W, CROP_H, image::imageops::FilterType::Triangle);
            let rgb = resized.to_rgb8();
            let raw = rgb.into_raw();
            if raw.len() == CROP_BYTES {
                bytes.extend_from_slice(&raw);
            } else {
                tracing::warn!(
                    expected = CROP_BYTES,
                    actual = raw.len(),
                    "crop {i} resize produced unexpected size, zero-filling"
                );
                bytes.resize(bytes.len() + CROP_BYTES, 0);
            }

            metas.push(CropMeta {
                det_index: i as u16,
                class_id: cls,
                confidence: conf,
                src_bbox: [x1, y1, x2, y2],
            });
        }

        if total > MAX_CROPS {
            tracing::warn!(actual = total, cap = MAX_CROPS, "crop batch truncated");
        }
    }

    CropBatchJob {
        frame_index: frame.meta.index,
        timestamp_ns: now_ns(),
        frame_w: results.orig_shape.w as u32,
        frame_h: results.orig_shape.h as u32,
        metas,
        bytes,
    }
}

fn now_ns() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

#[cfg(all(test, feature = "bus-poses"))]
mod tests {
    use super::*;
    use mana_core::results::{Boxes, Keypoints};
    use mana_core::Dims;
    use ndarray::Array2;
    use std::sync::Arc;

    fn results_with_poses(count: usize) -> Results {
        let shape = Dims::new(480, 640);
        let mut results = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        let mut boxes = Array2::zeros((count, 6));
        let mut keypoints = Array2::zeros((count, COCO_KEYPOINTS * 3));
        for i in 0..count {
            boxes[[i, 0]] = i as f32;
            boxes[[i, 1]] = 2.0;
            boxes[[i, 2]] = 30.0;
            boxes[[i, 3]] = 40.0;
            boxes[[i, 4]] = 0.9;
            for k in 0..COCO_KEYPOINTS {
                let off = k * 3;
                keypoints[[i, off]] = k as f32;
                keypoints[[i, off + 1]] = (100 + k) as f32;
                keypoints[[i, off + 2]] = k as f32 / 20.0;
            }
        }
        results.boxes = Some(Boxes::new(boxes, shape));
        results.keypoints = Some(Keypoints::new(keypoints, shape, COCO_KEYPOINTS));
        results
    }

    #[test]
    fn detection_conversion_sets_frame_index() {
        let results = results_with_poses(1);
        let msg = results_to_detection_msg(&results, 27);
        assert_eq!(msg.frame_index, 27);
        assert_eq!(msg.count, 1);
    }

    #[test]
    fn pose_conversion_preserves_coco_order_and_truncates() {
        let results = results_with_poses(MAX_POSES + 1);
        let msg = results_to_pose_msg(&results, 31);
        assert_eq!(msg.frame_index, 31);
        assert_eq!(msg.count as usize, MAX_POSES);
        assert_eq!(msg.frame_w, 640);
        assert_eq!(msg.frame_h, 480);
        assert_eq!(msg.poses[0].keypoints[0].x, 0.0);
        assert_eq!(msg.poses[0].keypoints[16].x, 16.0);
        assert_eq!(msg.poses[0].keypoints[16].confidence, 0.8);
    }
}

#[cfg(all(test, feature = "bus-segments"))]
mod segment_tests {
    use super::*;
    use mana_bus::payload::{MAX_SEGMENTS, MAX_SEGMENT_POINTS};
    use mana_core::results::{BboxJson, Polygon, Polygons};
    use mana_core::Dims;
    use std::sync::Arc;

    fn segment_results(segment_count: usize, point_count: usize) -> Results {
        let shape = Dims::new(480, 640);
        let names: Arc<[String]> = Arc::from(vec!["person".into(), "bed".into()]);
        let mut results = Results::new(shape, "test.jpg".into(), names);
        let points = (0..point_count)
            .map(|i| (i as f32, (i + 1) as f32))
            .collect::<Vec<_>>();
        let items = (0..segment_count)
            .map(|i| Polygon {
                points: points.clone(),
                class: i % 2,
                confidence: 0.75,
                bbox: BboxJson {
                    x1: 1.0,
                    y1: 2.0,
                    x2: 3.0,
                    y2: 4.0,
                },
            })
            .collect();
        results.polygons = Some(Polygons::new(items, shape));
        results
    }

    #[test]
    fn segment_conversion_preserves_frame_metadata() {
        let results = segment_results(1, 3);
        let msg = results_to_segment_msg(&results, 42);

        assert_eq!(msg.frame_index, 42);
        assert_eq!(msg.frame_w, 640);
        assert_eq!(msg.frame_h, 480);
        assert_eq!(msg.count, 1);
        assert_eq!(msg.segments[0].class_name_str(), "person");
        assert_eq!(msg.segments[0].points().len(), 3);
    }

    #[test]
    fn segment_conversion_empty_without_polygons() {
        let shape = Dims::new(480, 640);
        let results = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        let msg = results_to_segment_msg(&results, 7);

        assert_eq!(msg.frame_index, 7);
        assert_eq!(msg.count, 0);
        assert_eq!(msg.frame_w, 640);
        assert_eq!(msg.frame_h, 480);
    }

    #[test]
    fn segment_conversion_truncates_segments_and_points() {
        let results = segment_results(MAX_SEGMENTS + 5, MAX_SEGMENT_POINTS + 5);
        let msg = results_to_segment_msg(&results, 1);

        assert_eq!(msg.as_slice().len(), MAX_SEGMENTS);
        assert_eq!(msg.as_slice()[0].points().len(), MAX_SEGMENT_POINTS);
        assert_eq!(
            msg.as_slice()[0].points()[MAX_SEGMENT_POINTS - 1].x,
            (MAX_SEGMENT_POINTS - 1) as f32
        );
    }
}
