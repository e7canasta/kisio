//! Mask decoding and mask-to-polygon conversion for segmentation models.

use image::{GrayImage, Luma};
use mana_core::results::{BboxJson, Polygon, Polygons};
use mana_image::{
    approximate_polygon_dp, arc_length, find_contours,
    largest_connected_component,
};
#[cfg(any(test, feature = "diagnostics"))]
use mana_image::count_foreground;
use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;

use super::SpatialContext;
use crate::Detection;

/// Per-instance intermediate masks and contours produced by segmentation.
#[cfg(feature = "diagnostics")]
#[derive(Debug, Clone)]
pub struct SegmentMaskDiagnostic {
    /// Position of this instance in the NMS-kept result list.
    pub detection_index: usize,
    /// Class ID.
    pub class: usize,
    /// Detection confidence.
    pub confidence: f32,
    /// Bounding box in letterboxed inference coordinates.
    pub bbox_inference: [f32; 4],
    /// Bounding box in original-image coordinates.
    pub bbox_original: [f32; 4],
    /// Complete binary instance mask in inference coordinates.
    pub inference_mask: GrayImage,
    /// Largest connected component selected for polygon extraction.
    pub inference_component_mask: GrayImage,
    /// Native-size binary mask decoded directly into original-image coordinates.
    pub original_mask: GrayImage,
    /// Unsimplified selected contour in inference coordinates.
    pub raw_contour_inference: Vec<(f32, f32)>,
    /// Douglas-Peucker polygon in inference coordinates.
    pub polygon_inference: Vec<(f32, f32)>,
    /// Unsimplified selected contour in original-image coordinates.
    pub raw_contour_original: Vec<(f32, f32)>,
    /// Douglas-Peucker polygon in original-image coordinates.
    pub polygon_original: Vec<(f32, f32)>,
    /// Foreground pixels in the complete inference mask.
    pub mask_area: u64,
    /// Foreground pixels in the selected connected component.
    pub component_area: u64,
}

struct DecodedInstance {
    polygon: Polygon,
    #[cfg(feature = "diagnostics")]
    diagnostic: SegmentMaskDiagnostic,
}

/// Build segmentation polygons for the NMS-kept detections.
pub(crate) fn build_polygons(
    spatial: &SpatialContext,
    dets: &[Detection],
    keep: &[usize],
    num_kept: usize,
    protos: &[f32],
    proto_shape: &[usize],
) -> Option<Polygons> {
    let proto = ProtoTensor::new(protos, proto_shape)?;

    let items: Vec<Polygon> = keep
        .par_iter()
        .take(num_kept)
        .enumerate()
        .filter_map(|(detection_index, &candidate_index)| {
            decode_detection(spatial, &dets[candidate_index], detection_index, proto)
                .map(|instance| instance.polygon)
        })
        .collect();

    polygons_from_items(items, spatial.transform.orig_shape)
}

/// Build polygons and retain the intermediate masks used to produce them.
#[cfg(feature = "diagnostics")]
pub(crate) fn build_polygons_with_diagnostics(
    spatial: &SpatialContext,
    dets: &[Detection],
    keep: &[usize],
    num_kept: usize,
    protos: &[f32],
    proto_shape: &[usize],
) -> (Option<Polygons>, Vec<SegmentMaskDiagnostic>) {
    let Some(proto) = ProtoTensor::new(protos, proto_shape) else {
        return (None, Vec::new());
    };

    let instances: Vec<DecodedInstance> = keep
        .par_iter()
        .take(num_kept)
        .enumerate()
        .filter_map(|(detection_index, &candidate_index)| {
            decode_detection(spatial, &dets[candidate_index], detection_index, proto)
        })
        .collect();

    let items = instances.iter().map(|instance| instance.polygon.clone()).collect();
    let diagnostics = instances.into_iter().map(|instance| instance.diagnostic).collect();
    (polygons_from_items(items, spatial.transform.orig_shape), diagnostics)
}

fn polygons_from_items(items: Vec<Polygon>, orig_shape: mana_core::Dims) -> Option<Polygons> {
    if items.is_empty() {
        None
    } else {
        Some(Polygons::new(items, orig_shape))
    }
}

/// Reshaped proto tensor ready for mask decoding.
///
/// Wraps the `[nm, mh*mw]` prototype channels view together with
/// spatial dimensions so callers pass a single handle instead of
/// (matrix, width, height) tuples.
///
/// Construct via [`ProtoTensor::new`]; the constructor validates that
/// spatial dimensions match the underlying data.
#[derive(Clone, Copy)]
pub struct ProtoTensor<'a> {
    matrix: ArrayView2<'a, f32>,
    width: u32,
    height: u32,
}

impl<'a> ProtoTensor<'a> {
    /// Build a [`ProtoTensor`] from raw data and a `[1, nm, mh, mw]` shape.
    pub fn new(data: &'a [f32], shape: &[usize]) -> Option<Self> {
        if shape.len() != 4 || shape[0] != 1 {
            return None;
        }
        let channels = shape[1];
        let height = shape[2] as u32;
        let width = shape[3] as u32;
        if channels == 0 || width == 0 || height == 0 {
            return None;
        }
        let matrix = ArrayView2::from_shape((channels, (width * height) as usize), data).ok()?;
        Some(Self { matrix, width, height })
    }

    /// Number of prototype channels (e.g. 32 for YOLO segment models).
    pub fn channels(&self) -> usize {
        self.matrix.nrows()
    }

    /// Proto spatial width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Proto spatial height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }
}

fn decode_detection(
    spatial: &SpatialContext,
    detection: &Detection,
    #[allow(unused_variables)] detection_index: usize,
    proto: ProtoTensor<'_>,
) -> Option<DecodedInstance> {
    if detection.mask_coeffs.len() != proto.channels() {
        tracing::warn!(
            "segment: mask coefficient count {} does not match proto channels {}",
            detection.mask_coeffs.len(),
            proto.channels()
        );
        return None;
    }

    let logits = combine_proto_logits(&detection.mask_coeffs, &proto);
    let inference_mask = decode_inference_mask(
        &logits,
        &proto,
        spatial,
        &detection.inference_bbox,
    );
    let component = largest_connected_component(&inference_mask)?;
    let contours = find_contours(&component.mask);
    let outer = contours.first()?;
    if outer.points.len() < 3 {
        return None;
    }

    let epsilon = (arc_length(&outer.points, true) * 0.002).max(1.0);
    let simplified = approximate_polygon_dp(&outer.points, epsilon, true);
    if simplified.len() < 3 {
        return None;
    }

    let clipped_bbox = spatial.transform.clip_coords(&detection.bbox);
    let polygon_original = spatial.transform.map_contour(&simplified);
    if polygon_original.len() < 3 {
        return None;
    }

    let polygon = Polygon {
        points: polygon_original.clone(),
        class: detection.class,
        confidence: detection.score,
        bbox: BboxJson {
            x1: clipped_bbox[0],
            y1: clipped_bbox[1],
            x2: clipped_bbox[2],
            y2: clipped_bbox[3],
        },
    };

    #[cfg(feature = "diagnostics")]
    let diagnostic = {
        let raw_contour_inference = outer
            .points
            .iter()
            .map(|&(x, y)| (x as f32, y as f32))
            .collect();
        let polygon_inference = simplified
            .iter()
            .map(|&(x, y)| (x as f32, y as f32))
            .collect();
        let raw_contour_original = spatial.transform.map_contour(&outer.points);
        let original_mask = decode_original_mask(
            &logits,
            &proto,
            spatial,
            &clipped_bbox,
        );

        SegmentMaskDiagnostic {
            detection_index,
            class: detection.class,
            confidence: detection.score,
            bbox_inference: clip_bbox(
                detection.inference_bbox,
                spatial.inference_shape.w,
                spatial.inference_shape.h,
            ),
            bbox_original: clipped_bbox,
            inference_mask,
            inference_component_mask: component.mask,
            original_mask,
            raw_contour_inference,
            polygon_inference,
            raw_contour_original,
            polygon_original,
            mask_area: count_foreground(&inference_mask),
            component_area: component.area,
        }
    };

    Some(DecodedInstance {
        polygon,
        #[cfg(feature = "diagnostics")]
        diagnostic,
    })
}

/// Combine mask coefficients with prototype channels via dot product.
///
/// Returns the raw logits (before sigmoid).  Use [`decode_inference_mask`]
/// or [`decode_original_mask`] to produce a binary mask image.
#[must_use]
pub fn combine_proto_logits(coefficients: &[f32], proto: &ProtoTensor<'_>) -> Vec<f32> {
    ArrayView1::from(coefficients).dot(&proto.matrix).into_raw_vec_and_offset().0
}

/// Decode a binary instance mask in inference (letterboxed) coordinates.
///
/// Applies sigmoid to the combined logits and upscales from proto space
/// to the inference resolution, cropping to the bounding box and
/// letterbox content region.
#[must_use]
pub fn decode_inference_mask(
    logits: &[f32],
    proto: &ProtoTensor<'_>,
    spatial: &SpatialContext,
    bbox: &[f32; 4],
) -> GrayImage {
    let width = spatial.inference_shape.w;
    let height = spatial.inference_shape.h;
    let proto_width = proto.width();
    let proto_height = proto.height();
    let mut mask = GrayImage::new(width, height);
    let bbox = clip_bbox(*bbox, width, height);

    let (scale_y, scale_x) = spatial.transform.scale;
    let (pad_top, pad_left) = spatial.transform.padding;
    let content_width = (spatial.transform.orig_shape.w as f32 * scale_x).round();
    let content_height = (spatial.transform.orig_shape.h as f32 * scale_y).round();
    let content_right = pad_left + content_width;
    let content_bottom = pad_top + content_height;

    for y in 0..height {
        let py = y as f32 + 0.5;
        if py < bbox[1] || py >= bbox[3] || py < pad_top || py >= content_bottom {
            continue;
        }
        for x in 0..width {
            let px = x as f32 + 0.5;
            if px < bbox[0] || px >= bbox[2] || px < pad_left || px >= content_right {
                continue;
            }

            let source_x = px * proto_width as f32 / width as f32 - 0.5;
            let source_y = py * proto_height as f32 / height as f32 - 0.5;
            if sample_bilinear(logits, proto_width, proto_height, source_x, source_y) > 0.0 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
    }

    mask
}

/// Decode a binary instance mask in original-image coordinates.
///
/// Directly maps from proto space to original resolution by applying
/// the inverse letterbox transform during bilinear sampling.  This
/// avoids the quality loss of upscaling an intermediate inference mask.
#[must_use]
pub fn decode_original_mask(
    logits: &[f32],
    proto: &ProtoTensor<'_>,
    spatial: &SpatialContext,
    bbox: &[f32; 4],
) -> GrayImage {
    let width = spatial.transform.orig_shape.w;
    let height = spatial.transform.orig_shape.h;
    let inference_width = spatial.inference_shape.w as f32;
    let inference_height = spatial.inference_shape.h as f32;
    let proto_width = proto.width();
    let proto_height = proto.height();
    let (scale_y, scale_x) = spatial.transform.scale;
    let (pad_top, pad_left) = spatial.transform.padding;
    let mut mask = GrayImage::new(width, height);

    for y in 0..height {
        let py = y as f32 + 0.5;
        if py < bbox[1] || py >= bbox[3] {
            continue;
        }
        for x in 0..width {
            let px = x as f32 + 0.5;
            if px < bbox[0] || px >= bbox[2] {
                continue;
            }

            let inference_x = px * scale_x + pad_left;
            let inference_y = py * scale_y + pad_top;
            let source_x = inference_x * proto_width as f32 / inference_width - 0.5;
            let source_y = inference_y * proto_height as f32 / inference_height - 0.5;
            if sample_bilinear(logits, proto_width, proto_height, source_x, source_y) > 0.0 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
    }

    mask
}

fn sample_bilinear(
    values: &[f32],
    width: u32,
    height: u32,
    x: f32,
    y: f32,
) -> f32 {
    let x = x.clamp(0.0, width.saturating_sub(1) as f32);
    let y = y.clamp(0.0, height.saturating_sub(1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(width as usize - 1);
    let y1 = (y0 + 1).min(height as usize - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let stride = width as usize;

    let top = values[y0 * stride + x0] * (1.0 - fx) + values[y0 * stride + x1] * fx;
    let bottom = values[y1 * stride + x0] * (1.0 - fx) + values[y1 * stride + x1] * fx;
    top * (1.0 - fy) + bottom * fy
}

fn clip_bbox(mut bbox: [f32; 4], width: u32, height: u32) -> [f32; 4] {
    bbox[0] = bbox[0].clamp(0.0, width as f32);
    bbox[1] = bbox[1].clamp(0.0, height as f32);
    bbox[2] = bbox[2].clamp(0.0, width as f32);
    bbox[3] = bbox[3].clamp(0.0, height as f32);
    bbox
}

#[cfg(test)]
mod tests {
    use super::*;
    use mana_core::{Dims, NmsParams, Task};
    use mana_geometry::Transform;
    use std::sync::Arc;

    fn make_spatial(transform: Transform, inference_shape: Dims) -> SpatialContext {
        SpatialContext { transform, inference_shape }
    }

    #[test]
    fn zero_logits_are_background() {
        let spatial = make_spatial(Transform::identity(Dims::new(8, 8)), Dims::new(8, 8));
        let proto_data = vec![0.0f32; 16];
        let proto = ProtoTensor::new(&proto_data, &[1, 1, 4, 4]).unwrap();
        let logits = vec![0.0; 16];
        let mask = decode_inference_mask(&logits, &proto, &spatial, &[0.0, 0.0, 8.0, 8.0]);
        assert_eq!(count_foreground(&mask), 0);
    }

    #[test]
    fn inference_mask_is_cropped_to_bbox() {
        let spatial = make_spatial(Transform::identity(Dims::new(8, 8)), Dims::new(8, 8));
        let proto_data = vec![10.0f32; 16];
        let proto = ProtoTensor::new(&proto_data, &[1, 1, 4, 4]).unwrap();
        let logits = vec![10.0; 16];
        let mask = decode_inference_mask(&logits, &proto, &spatial, &[2.0, 1.0, 6.0, 5.0]);
        assert_eq!(count_foreground(&mask), 16);
        assert_eq!(mask.get_pixel(1, 2)[0], 0);
        assert_eq!(mask.get_pixel(2, 1)[0], 255);
    }

    #[test]
    fn letterbox_padding_is_always_background() {
        let transform = Transform {
            orig_shape: Dims::new(4, 8),
            scale: (1.0, 1.0),
            padding: (2.0, 0.0),
            crop_offset: (0.0, 0.0),
        };
        let spatial = make_spatial(transform, Dims::new(8, 8));
        let proto_data = vec![10.0f32; 16];
        let proto = ProtoTensor::new(&proto_data, &[1, 1, 4, 4]).unwrap();
        let logits = vec![10.0; 16];
        let mask = decode_inference_mask(&logits, &proto, &spatial, &[0.0, 0.0, 8.0, 8.0]);
        assert_eq!(count_foreground(&mask), 32);
        assert_eq!(mask.get_pixel(4, 1)[0], 0);
        assert_eq!(mask.get_pixel(4, 2)[0], 255);
        assert_eq!(mask.get_pixel(4, 6)[0], 0);
    }

    #[test]
    fn original_mask_respects_original_bbox() {
        let transform = Transform {
            orig_shape: Dims::new(4, 8),
            scale: (1.0, 1.0),
            padding: (2.0, 0.0),
            crop_offset: (0.0, 0.0),
        };
        let spatial = make_spatial(transform, Dims::new(8, 8));
        let proto_data = vec![10.0f32; 16];
        let proto = ProtoTensor::new(&proto_data, &[1, 1, 4, 4]).unwrap();
        let logits = vec![10.0; 16];
        let mask = decode_original_mask(&logits, &proto, &spatial, &[2.0, 1.0, 6.0, 4.0]);
        assert_eq!(count_foreground(&mask), 12);
    }

    /// Roundtrip: mask → contour → polygon → raster → compare.
    ///
    /// Verifies that the full pipeline (decode, contour extraction, DP
    /// simplification, coordinate mapping, inverse mapping, rasterization)
    /// preserves the mask shape with IoU ≥ 0.97.  Uses only synthetic
    /// proto data — no OpenVINO needed.
    #[test]
    fn roundtrip_mask_to_polygon_to_mask() {
        // ── Setup: letterbox 1920×1080 → 640×640 ──────────────────
        let transform = Transform {
            orig_shape: Dims::new(1080, 1920),
            scale: (0.33333334, 0.33333334),
            padding: (140.0, 0.0),
            crop_offset: (0.0, 0.0),
        };
        let spatial = make_spatial(transform, Dims::new(640, 640));

        // ── Proto: 2 channels, 160×160. Channel 0 activates a rectangle ──
        let mw = 160u32;
        let mh = 160u32;
        let nm = 2usize;
        let proto_size = (mh * mw) as usize;
        let mut proto_data = vec![0.0f32; nm * proto_size];
        // Blob in channel 0: rows 60-80, cols 50-70
        // After letterbox crop (pad_top=140 → crop_y=35), blob rows are
        // 60-80 in proto → (60-35)*4=100 .. (80-35)*4=180 in inference.
        // Blob cols 50-70 → (50-0)*4=200 .. (70-0)*4=280 in inference.
        for r in 60u32..81u32 {
            for c in 50u32..71u32 {
                proto_data[r as usize * mw as usize + c as usize] = 10.0;
            }
        }

        let proto = ProtoTensor::new(&proto_data, &[1, nm, mh as usize, mw as usize])
            .expect("proto should be valid");

        // Coefficients: 1.0 on channel 0, 0.0 on channel 1
        let coeffs = vec![1.0f32, 0.0];

        // ── Decode inference mask ──────────────────────────────────
        let logits = combine_proto_logits(&coeffs, &proto);
        let inference_mask = decode_inference_mask(
            &logits,
            &proto,
            &spatial,
            &[0.0, 0.0, 640.0, 640.0], // full-image bbox
        );
        let fg_original = count_foreground(&inference_mask);
        assert!(fg_original > 100, "should have foreground pixels, got {fg_original}");

        // ── Extract contour, simplify, map → original coords ──────
        let component = largest_connected_component(&inference_mask)
            .expect("should find component");
        let contours = find_contours(&component.mask);
        let outer = contours.first().expect("should have contour");
        let epsilon = (arc_length(&outer.points, true) * 0.002).max(1.0);
        let simplified = approximate_polygon_dp(&outer.points, epsilon, true);
        let polygon_original = spatial.transform.map_contour(&simplified);

        // ── Inverse map → inference coords, rasterize ─────────────
        let poly_infer = spatial.transform.inverse_map_contour(
            &polygon_original,
            spatial.inference_shape.w,
            spatial.inference_shape.h,
        );
        let poly_f32: Vec<(f32, f32)> = poly_infer
            .iter()
            .map(|&(x, y)| (x as f32, y as f32))
            .collect();
        let rasterized = mana_image::rasterize_polygon(
            spatial.inference_shape.w,
            spatial.inference_shape.h,
            &poly_f32,
        );

        // ── Verify IoU ≥ 0.98 ─────────────────────────────────────
        let intersection: u64 = inference_mask
            .pixels()
            .zip(rasterized.pixels())
            .map(|(a, b)| ((a.0[0] > 128) && (b.0[0] > 128)) as u64)
            .sum();
        let union: u64 = inference_mask
            .pixels()
            .zip(rasterized.pixels())
            .map(|(a, b)| ((a.0[0] > 128) || (b.0[0] > 128)) as u64)
            .sum();
        let iou = if union > 0 {
            intersection as f64 / union as f64
        } else {
            1.0
        };
        assert!(
            iou >= 0.97,
            "roundtrip IoU {iou:.4} below threshold 0.97; fg_original={fg_original}, fg_rasterized={}",
            count_foreground(&rasterized),
        );
    }
}
