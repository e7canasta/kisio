//! Segmentation post-processing — YOLO detection head parsing + dispatch to
//! mask-to-polygon pipeline in [`crate::mask`].

use crate::extract::{extract_transposed_candidates, find_best_class_nontransposed, ScoreBuffer};
use crate::mask;
use crate::shape;
use crate::Detection;
use mana_core::results::{Boxes, Polygons};
use mana_geometry::xywh_to_xyxy;

use super::PostprocessInput;

pub(crate) fn postprocess_segment(input: &PostprocessInput) -> (Option<Boxes>, Option<Polygons>) {
    let Some(prepared) = prepare_segment(input) else {
        return (None, None);
    };

    let spatial = input.spatial();
    let polygons = if let (Some(protos_data), Some(proto_shape)) = (
        input.protos_data.as_deref(),
        input.protos_shape.as_deref(),
    ) {
        mask::build_polygons(
            &spatial,
            &prepared.detections,
            &prepared.keep,
            prepared.boxes.len(),
            protos_data,
            proto_shape,
        )
    } else {
        tracing::warn!("segment: protos tensor missing, skipping polygon extraction");
        None
    };

    (Some(prepared.boxes), polygons)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn postprocess_segment_with_diagnostics(
    input: &PostprocessInput,
) -> (Option<Boxes>, Option<Polygons>, Vec<mask::SegmentMaskDiagnostic>) {
    let Some(prepared) = prepare_segment(input) else {
        return (None, None, Vec::new());
    };

    let spatial = input.spatial();
    let (polygons, diagnostics) = if let (Some(protos_data), Some(proto_shape)) = (
        input.protos_data.as_deref(),
        input.protos_shape.as_deref(),
    ) {
        mask::build_polygons_with_diagnostics(
            &spatial,
            &prepared.detections,
            &prepared.keep,
            prepared.boxes.len(),
            protos_data,
            proto_shape,
        )
    } else {
        tracing::warn!("segment: protos tensor missing, skipping polygon extraction");
        (None, Vec::new())
    };

    (Some(prepared.boxes), polygons, diagnostics)
}

struct PreparedSegment {
    detections: Vec<Detection>,
    keep: Vec<usize>,
    boxes: Boxes,
}

fn prepare_segment(input: &PostprocessInput) -> Option<PreparedSegment> {
    // Derive nm from proto tensor shape when available (dynamic),
    // fall back to model metadata.
    let num_masks = input.protos_shape.as_ref()
        .and_then(|s| if s.len() == 4 { Some(s[1]) } else { None })
        .or(input.nm)
        .unwrap_or(32);

    let sh = shape::parse_shape(&input.output_shape);
    if input.output.is_empty() || sh.num_preds == 0 {
        tracing::warn!("segment: empty output or zero predictions (shape={:?})", input.output_shape);
        return None;
    }

    let actual_features = input.output.len() / sh.num_preds.max(1);
    let num_classes = actual_features.saturating_sub(4 + num_masks).max(1);
    let feat_count = 4 + num_classes + num_masks;

    let dets = extract_candidates(input, num_classes, num_masks, sh.num_preds, feat_count, sh.is_transposed);

    if dets.is_empty() {
        tracing::info!("segment: no candidates above confidence threshold");
        return None;
    }

    let (boxes_data, keep) = crate::extract::build_boxes_and_keep(
        &dets,
        input.nms.iou_threshold,
        input.nms.max_det,
        &input.transform,
    );
    let orig_shape = input.transform.orig_shape;

    Some(PreparedSegment {
        detections: dets,
        keep,
        boxes: Boxes::new(boxes_data, orig_shape),
    })
}

fn extract_candidates(
    input: &PostprocessInput,
    num_classes: usize,
    num_masks: usize,
    num_preds: usize,
    feat_count: usize,
    is_transposed: bool,
) -> Vec<Detection> {
    let output = &input.output;
    let t = &input.transform;

    if !is_transposed {
        let mut buf = ScoreBuffer::default();
        find_best_class_nontransposed(output, num_classes, num_preds, &mut buf);

        let mut dets = Vec::new();
        for idx in 0..num_preds {
            if buf.max_scores[idx] <= input.nms.confidence_threshold {
                continue;
            }
            let cx = output[idx];
            let cy = output[num_preds + idx];
            let w = output[2 * num_preds + idx];
            let h = output[3 * num_preds + idx];
            let xyxy = xywh_to_xyxy(cx, cy, w, h);
            let bbox = t.scale_coords(&xyxy);

            let coeff_base = (4 + num_classes) * num_preds;
            let coeffs: Vec<f32> = (0..num_masks)
                .map(|m| {
                    let off = coeff_base + m * num_preds + idx;
                    output.get(off).copied()
                        .unwrap_or_else(|| panic!("mask coeff OOB: off={off} len={} — output tensor shorter than expected feat_count={feat_count}", output.len()))
                })
                .collect();

            let mut d = Detection::new(xyxy, bbox, buf.max_scores[idx], buf.max_classes[idx]);
            d.mask_coeffs = coeffs;
            dets.push(d);
        }
        dets
    } else {
        extract_transposed_candidates(
            output, num_preds, num_classes, feat_count,
            input.nms.confidence_threshold, t,
            |d, base| {
                let coeff_start = base + 4 + num_classes;
                d.mask_coeffs = (0..num_masks)
                    .map(|m| {
                        let off = coeff_start + m;
                        output.get(off).copied()
                            .unwrap_or_else(|| panic!("mask coeff OOB: off={off} len={} — output tensor shorter than expected", output.len()))
                    })
                    .collect();
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mana_core::{Dims, NmsParams, Task};
    use mana_geometry::Transform;

    #[test]
    fn detect_without_protos() {
        let nm = 32;
        let num_preds = 2;
        let feat_count = 4 + 1 + nm;
        let mut output = vec![0.0f32; num_preds * feat_count];
        output[0] = 100.0; output[1] = 100.0; output[2] = 40.0; output[3] = 40.0; output[4] = 0.9;
        let base = feat_count;
        output[base] = 400.0; output[base+1] = 400.0; output[base+2] = 30.0; output[base+3] = 30.0; output[base+4] = 0.85;

        let shape = vec![1usize, num_preds, feat_count];
        let inp = PostprocessInput {
            output,
            output_shape: shape,
            task: Task::Segment,
            end2end: false,
            kpt_shape: None,
            nm: Some(nm),
            protos_data: None,
            protos_shape: None,
            transform: Transform::identity(mana_core::Dims::new(640, 640)),
            inference_shape: Dims::new(640, 640),
            nms: NmsParams::default(),
            names: std::sync::Arc::from(vec!["object".into()]),
            path: "test".into(),
        };
        let (boxes, polygons) = postprocess_segment(&inp);
        let boxes = boxes.unwrap();
        assert_eq!(boxes.len(), 2);
        assert!(polygons.is_none());
    }

    #[test]
    fn with_protos_generates_polygons() {
        let nm = 4;
        let num_preds = 1;
        let feat_count = 4 + 1 + nm;
        let mut output = vec![0.0f32; num_preds * feat_count];
        output[0] = 320.0; output[1] = 320.0; output[2] = 400.0; output[3] = 400.0; output[4] = 0.95;
        for m in 0..nm { output[5 + m] = 1.0; }

        let mw = 8u32;
        let mh = 8u32;
        let proto_size = 1 * nm * mh as usize * mw as usize;
        let protos: Vec<f32> = vec![1.0f32; proto_size];
        let proto_shape = vec![1usize, nm, mh as usize, mw as usize];

        let shape = vec![1usize, num_preds, feat_count];
        let inp = PostprocessInput {
            output,
            output_shape: shape,
            task: Task::Segment,
            end2end: false,
            kpt_shape: None,
            nm: Some(nm),
            protos_data: Some(protos),
            protos_shape: Some(proto_shape),
            transform: Transform::identity(mana_core::Dims::new(640, 640)),
            inference_shape: Dims::new(640, 640),
            nms: NmsParams::default(),
            names: std::sync::Arc::from(vec!["object".into()]),
            path: "test".into(),
        };
        let (boxes, polygons) = postprocess_segment(&inp);
        let boxes = boxes.unwrap();
        assert_eq!(boxes.len(), 1);
        let poly = polygons.unwrap();
        assert!(!poly.items.is_empty());
        assert!(poly.items[0].points.len() >= 3);
    }

    #[test]
    fn empty_output() {
        let shape = vec![1usize, 0, 0];
        let inp = PostprocessInput {
            output: Vec::new(),
            output_shape: shape,
            task: Task::Segment,
            end2end: false,
            kpt_shape: None,
            nm: None,
            protos_data: None,
            protos_shape: None,
            transform: Transform::identity(mana_core::Dims::new(640, 640)),
            inference_shape: Dims::new(640, 640),
            nms: NmsParams::default(),
            names: std::sync::Arc::from(vec!["object".into()]),
            path: "test".into(),
        };
        let (boxes, polygons) = postprocess_segment(&inp);
        assert!(boxes.is_none());
        assert!(polygons.is_none());
    }
}
