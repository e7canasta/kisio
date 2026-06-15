//! Pose post-processing - bounding boxes + COCO skeletal keypoints.

use crate::extract::{find_best_class_nontransposed, ScoreBuffer};
use crate::shape;
use crate::Detection;
use mana_core::results::{Boxes, Keypoints};
use mana_geometry::xywh_to_xyxy;
use ndarray::Array2;

use super::PostprocessInput;

pub(crate) fn postprocess_pose(input: &PostprocessInput) -> (Option<Boxes>, Option<Keypoints>) {
    let (num_keypoints, kpt_dim) = input.kpt_shape.unwrap_or_else(|| {
        tracing::warn!("pose: kpt_shape is None, defaulting to (17, 3)");
        (17, 3)
    });

    if num_keypoints == 0 || kpt_dim != 3 {
        tracing::warn!(
            "pose: unsupported keypoint shape ({num_keypoints}, {kpt_dim}); expected Kx3"
        );
        return (None, None);
    }

    if input.end2end {
        postprocess_end2end(input, num_keypoints)
    } else {
        postprocess_classic(input, num_keypoints)
    }
}

fn postprocess_classic(
    input: &PostprocessInput,
    num_keypoints: usize,
) -> (Option<Boxes>, Option<Keypoints>) {
    let sh = shape::parse_shape(&input.output_shape);
    let Some(feat_count) = validated_feature_count(input, sh.num_preds) else {
        return (None, None);
    };
    let min_features = 4 + num_keypoints * 3;
    if feat_count <= min_features {
        tracing::warn!(
            "pose: insufficient classic features (got {feat_count}, need at least {})",
            min_features + 1
        );
        return (None, None);
    }
    let num_classes = feat_count - min_features;

    let dets = if sh.is_transposed {
        extract_classic_transposed(input, sh.num_preds, feat_count, num_classes, num_keypoints)
    } else {
        extract_classic_nontransposed(input, sh.num_preds, num_classes, num_keypoints)
    };
    build_nms_results(input, &dets, num_keypoints)
}

fn postprocess_end2end(
    input: &PostprocessInput,
    num_keypoints: usize,
) -> (Option<Boxes>, Option<Keypoints>) {
    let expected_features = 6 + num_keypoints * 3;
    let Some((num_preds, feat_count)) = end2end_shape(input, expected_features) else {
        return (None, None);
    };
    if feat_count != expected_features {
        tracing::warn!(
            "pose: incompatible end-to-end shape {:?}; expected {expected_features} features",
            input.output_shape
        );
        return (None, None);
    }
    let layout = choose_end2end_layout(input, num_preds, feat_count);

    let mut dets = Vec::new();
    for pred in 0..num_preds {
        if dets.len() >= input.nms.max_det {
            break;
        }
        let score = end2end_value(input, layout, num_preds, feat_count, pred, 4);
        if !valid_score(score) || score <= input.nms.confidence_threshold {
            continue;
        }
        let raw_class = end2end_value(input, layout, num_preds, feat_count, pred, 5);
        let Some(class) = valid_class(raw_class, input.names.len()) else {
            tracing::warn!(
                class = raw_class,
                "pose: ignoring end-to-end row with invalid class"
            );
            continue;
        };
        let inference_bbox = [
            end2end_value(input, layout, num_preds, feat_count, pred, 0),
            end2end_value(input, layout, num_preds, feat_count, pred, 1),
            end2end_value(input, layout, num_preds, feat_count, pred, 2),
            end2end_value(input, layout, num_preds, feat_count, pred, 3),
        ];
        if !inference_bbox.iter().all(|v| v.is_finite()) {
            tracing::warn!("pose: ignoring end-to-end row with non-finite bbox");
            continue;
        }
        if inference_bbox[2] <= inference_bbox[0] || inference_bbox[3] <= inference_bbox[1] {
            tracing::warn!("pose: ignoring end-to-end row with invalid bbox");
            continue;
        }

        let mut keypoints = Vec::with_capacity(num_keypoints);
        let mut valid = true;
        for k in 0..num_keypoints {
            let off = 6 + k * 3;
            let x = end2end_value(input, layout, num_preds, feat_count, pred, off);
            let y = end2end_value(input, layout, num_preds, feat_count, pred, off + 1);
            let confidence = end2end_value(input, layout, num_preds, feat_count, pred, off + 2);
            if !x.is_finite() || !y.is_finite() || !valid_score(confidence) {
                valid = false;
                break;
            }
            keypoints.push(map_keypoint(input, x, y, confidence));
        }
        if !valid {
            tracing::warn!("pose: ignoring end-to-end row with non-finite keypoint");
            continue;
        }

        let bbox = input.transform.scale_coords(&inference_bbox);
        let mut det = Detection::new(inference_bbox, bbox, score, class);
        det.keypoints = keypoints;
        dets.push(det);
    }

    debug_assert_eq!(input.output.len(), num_preds * feat_count);
    build_direct_results(input, &dets, num_keypoints)
}

fn extract_classic_nontransposed(
    input: &PostprocessInput,
    num_preds: usize,
    num_classes: usize,
    num_keypoints: usize,
) -> Vec<Detection> {
    let output = &input.output;
    let mut scores = ScoreBuffer::default();
    find_best_class_nontransposed(output, num_classes, num_preds, &mut scores);
    let kpt_base = (4 + num_classes) * num_preds;
    let mut dets = Vec::new();

    for idx in 0..num_preds {
        if scores.max_scores[idx] <= input.nms.confidence_threshold {
            continue;
        }
        let inference_bbox = xywh_to_xyxy(
            output[idx],
            output[num_preds + idx],
            output[2 * num_preds + idx],
            output[3 * num_preds + idx],
        );
        let bbox = input.transform.scale_coords(&inference_bbox);
        let mut det = Detection::new(
            inference_bbox,
            bbox,
            scores.max_scores[idx],
            scores.max_classes[idx],
        );
        for k in 0..num_keypoints {
            let off = kpt_base + k * 3 * num_preds + idx;
            det.keypoints.push(map_keypoint(
                input,
                output[off],
                output[off + num_preds],
                output[off + 2 * num_preds],
            ));
        }
        dets.push(det);
    }
    dets
}

fn extract_classic_transposed(
    input: &PostprocessInput,
    num_preds: usize,
    feat_count: usize,
    num_classes: usize,
    num_keypoints: usize,
) -> Vec<Detection> {
    let mut dets = Vec::new();
    for row in input.output.chunks_exact(feat_count).take(num_preds) {
        let Some((class, score)) = row[4..4 + num_classes]
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, score)| score.is_finite())
            .max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            continue;
        };
        if score <= input.nms.confidence_threshold {
            continue;
        }

        let inference_bbox = xywh_to_xyxy(row[0], row[1], row[2], row[3]);
        let bbox = input.transform.scale_coords(&inference_bbox);
        let mut det = Detection::new(inference_bbox, bbox, score, class);
        let kpt_base = 4 + num_classes;
        for k in 0..num_keypoints {
            let off = kpt_base + k * 3;
            det.keypoints
                .push(map_keypoint(input, row[off], row[off + 1], row[off + 2]));
        }
        dets.push(det);
    }
    dets
}

fn build_nms_results(
    input: &PostprocessInput,
    dets: &[Detection],
    num_keypoints: usize,
) -> (Option<Boxes>, Option<Keypoints>) {
    if dets.is_empty() {
        return (None, None);
    }
    let (boxes_data, keep) = crate::extract::build_boxes_and_keep(
        dets,
        input.nms.iou_threshold,
        input.nms.max_det,
        &input.transform,
    );
    let selected: Vec<&Detection> = keep
        .iter()
        .take(boxes_data.nrows())
        .map(|&idx| &dets[idx])
        .collect();
    build_results(input, boxes_data, &selected, num_keypoints)
}

fn build_direct_results(
    input: &PostprocessInput,
    dets: &[Detection],
    num_keypoints: usize,
) -> (Option<Boxes>, Option<Keypoints>) {
    if dets.is_empty() {
        return (None, None);
    }
    let mut boxes_data = Array2::zeros((dets.len(), 6));
    for (i, det) in dets.iter().enumerate() {
        let bbox = input.transform.clip_coords(&det.bbox);
        for col in 0..4 {
            boxes_data[[i, col]] = bbox[col];
        }
        boxes_data[[i, 4]] = det.score;
        boxes_data[[i, 5]] = det.class as f32;
    }
    let selected: Vec<&Detection> = dets.iter().collect();
    build_results(input, boxes_data, &selected, num_keypoints)
}

fn build_results(
    input: &PostprocessInput,
    boxes_data: Array2<f32>,
    selected: &[&Detection],
    num_keypoints: usize,
) -> (Option<Boxes>, Option<Keypoints>) {
    let mut kpt_data = Array2::zeros((selected.len(), num_keypoints * 3));
    for (row, det) in selected.iter().enumerate() {
        for (k, keypoint) in det.keypoints.iter().enumerate() {
            let off = k * 3;
            kpt_data[[row, off]] = keypoint[0];
            kpt_data[[row, off + 1]] = keypoint[1];
            kpt_data[[row, off + 2]] = keypoint[2];
        }
    }
    let shape = input.transform.orig_shape;
    (
        Some(Boxes::new(boxes_data, shape)),
        Some(Keypoints::new(kpt_data, shape, num_keypoints)),
    )
}

fn validated_feature_count(input: &PostprocessInput, num_preds: usize) -> Option<usize> {
    if input.output.is_empty() || num_preds == 0 || input.output.len() % num_preds != 0 {
        tracing::warn!(
            "pose: incompatible output shape {:?} for {} values",
            input.output_shape,
            input.output.len()
        );
        return None;
    }
    let feat_count = input.output.len() / num_preds;
    let shape_matches = match input.output_shape.as_slice() {
        [a, b] => (*a == feat_count && *b == num_preds) || (*a == num_preds && *b == feat_count),
        [1, a, b] => (*a == feat_count && *b == num_preds) || (*a == num_preds && *b == feat_count),
        _ => false,
    };
    if !shape_matches {
        tracing::warn!(
            "pose: unsupported or inconsistent shape {:?}",
            input.output_shape
        );
        return None;
    }
    Some(feat_count)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End2EndLayout {
    RowMajor,
    FeatureMajor,
}

#[derive(Debug, Clone, Copy)]
struct LayoutQuality {
    valid_scores: usize,
    valid_classes: usize,
    detections: usize,
}

fn end2end_shape(input: &PostprocessInput, expected_features: usize) -> Option<(usize, usize)> {
    let (a, b) = match input.output_shape.as_slice() {
        [a, b] => (*a, *b),
        [1, a, b] => (*a, *b),
        _ => {
            tracing::warn!(
                "pose: unsupported end-to-end shape {:?}",
                input.output_shape
            );
            return None;
        }
    };
    let (num_preds, feat_count) = if b == expected_features {
        (a, b)
    } else if a == expected_features {
        (b, a)
    } else {
        (a, b)
    };
    if num_preds == 0 || feat_count == 0 || a.checked_mul(b) != Some(input.output.len()) {
        tracing::warn!(
            "pose: inconsistent end-to-end shape {:?}",
            input.output_shape
        );
        return None;
    }
    Some((num_preds, feat_count))
}

fn choose_end2end_layout(
    input: &PostprocessInput,
    num_preds: usize,
    feat_count: usize,
) -> End2EndLayout {
    let row = layout_quality(input, End2EndLayout::RowMajor, num_preds, feat_count);
    let feature = layout_quality(input, End2EndLayout::FeatureMajor, num_preds, feat_count);
    if layout_better(feature, row, num_preds) {
        tracing::debug!(
            ?row,
            ?feature,
            "pose: using feature-major end-to-end output layout"
        );
        End2EndLayout::FeatureMajor
    } else {
        End2EndLayout::RowMajor
    }
}

fn layout_better(candidate: LayoutQuality, current: LayoutQuality, num_preds: usize) -> bool {
    let candidate_valid = candidate.valid_scores + candidate.valid_classes;
    let current_valid = current.valid_scores + current.valid_classes;
    let margin = (num_preds / 10).max(1);
    candidate_valid > current_valid + margin
        || (candidate_valid >= current_valid && candidate.detections > 0 && current.detections == 0)
}

fn layout_quality(
    input: &PostprocessInput,
    layout: End2EndLayout,
    num_preds: usize,
    feat_count: usize,
) -> LayoutQuality {
    let mut quality = LayoutQuality {
        valid_scores: 0,
        valid_classes: 0,
        detections: 0,
    };
    for pred in 0..num_preds {
        let score = end2end_value(input, layout, num_preds, feat_count, pred, 4);
        if valid_score(score) {
            quality.valid_scores += 1;
        }
        let class = end2end_value(input, layout, num_preds, feat_count, pred, 5);
        if valid_class(class, input.names.len()).is_some() {
            quality.valid_classes += 1;
        }
        if score > input.nms.confidence_threshold
            && valid_score(score)
            && valid_class(class, input.names.len()).is_some()
        {
            quality.detections += 1;
        }
    }
    quality
}

fn end2end_value(
    input: &PostprocessInput,
    layout: End2EndLayout,
    num_preds: usize,
    feat_count: usize,
    pred: usize,
    feature: usize,
) -> f32 {
    let index = match layout {
        End2EndLayout::RowMajor => pred * feat_count + feature,
        End2EndLayout::FeatureMajor => feature * num_preds + pred,
    };
    input.output[index]
}

fn valid_score(raw: f32) -> bool {
    raw.is_finite() && (0.0..=1.0).contains(&raw)
}

fn valid_class(raw: f32, num_classes: usize) -> Option<usize> {
    if !raw.is_finite() || raw < 0.0 || raw.fract() != 0.0 {
        return None;
    }
    let class = raw as usize;
    (class < num_classes).then_some(class)
}

fn map_keypoint(input: &PostprocessInput, x: f32, y: f32, confidence: f32) -> [f32; 3] {
    let mapped = input.transform.scale_coords(&[x, y, x, y]);
    [
        mapped[0].clamp(0.0, input.transform.orig_shape.w as f32),
        mapped[1].clamp(0.0, input.transform.orig_shape.h as f32),
        confidence,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use mana_core::{Dims, NmsParams, Task};
    use mana_geometry::Transform;
    use std::sync::Arc;

    fn input(output: Vec<f32>, shape: Vec<usize>, transform: Transform) -> PostprocessInput {
        PostprocessInput {
            output,
            output_shape: shape,
            task: Task::Pose,
            end2end: false,
            kpt_shape: Some((2, 3)),
            nm: None,
            protos_data: None,
            protos_shape: None,
            transform,
            inference_shape: Dims::new(640, 640),
            nms: NmsParams::default(),
            names: Arc::from(vec!["person".into()]),
            path: "test".into(),
        }
    }

    fn classic_columns(predictions: &[[f32; 11]]) -> Vec<f32> {
        let mut output = vec![0.0; predictions.len() * 11];
        for (p, row) in predictions.iter().enumerate() {
            for f in 0..11 {
                output[f * predictions.len() + p] = row[f];
            }
        }
        output
    }

    fn end2end_feature_major(rows: &[[f32; 12]]) -> Vec<f32> {
        let mut output = vec![0.0; rows.len() * 12];
        for (p, row) in rows.iter().enumerate() {
            for f in 0..12 {
                output[f * rows.len() + p] = row[f];
            }
        }
        output
    }

    #[test]
    fn classic_features_by_predictions() {
        let row = [
            200.0, 200.0, 50.0, 50.0, 0.95, 190.0, 190.0, 0.1, 210.0, 210.0, 0.8,
        ];
        let inp = input(
            classic_columns(&[row]),
            vec![1, 11, 1],
            Transform::identity(Dims::new(640, 640)),
        );
        let (boxes, keypoints) = postprocess_pose(&inp);
        assert_eq!(boxes.unwrap().len(), 1);
        let keypoints = keypoints.unwrap();
        assert_eq!(keypoints.num_keypoints, 2);
        assert_eq!(
            keypoints.data[[0, 2]],
            0.1,
            "low-confidence keypoint must be retained"
        );
    }

    #[test]
    fn classic_predictions_by_features() {
        let row = [
            200.0, 200.0, 50.0, 50.0, 0.95, 190.0, 190.0, 0.9, 210.0, 210.0, 0.8,
        ];
        let inp = input(
            row.to_vec(),
            vec![1, 1, 11],
            Transform::identity(Dims::new(640, 640)),
        );
        let (boxes, keypoints) = postprocess_pose(&inp);
        assert_eq!(boxes.unwrap().len(), 1);
        assert_eq!(keypoints.unwrap().data[[0, 3]], 210.0);
    }

    #[test]
    fn nms_keeps_keypoints_aligned_with_highest_score() {
        let high = [
            100.0, 100.0, 80.0, 80.0, 0.9, 11.0, 12.0, 0.7, 13.0, 14.0, 0.6,
        ];
        let low = [
            102.0, 102.0, 80.0, 80.0, 0.8, 51.0, 52.0, 0.7, 53.0, 54.0, 0.6,
        ];
        let inp = input(
            classic_columns(&[low, high]),
            vec![1, 11, 2],
            Transform::identity(Dims::new(640, 640)),
        );
        let (boxes, keypoints) = postprocess_pose(&inp);
        assert_eq!(boxes.unwrap().len(), 1);
        assert_eq!(keypoints.unwrap().data[[0, 0]], 11.0);
    }

    #[test]
    fn end2end_maps_letterbox_and_crop_without_nms() {
        let transform = Transform {
            orig_shape: Dims::new(480, 800),
            scale: (0.5, 0.5),
            padding: (20.0, 10.0),
            crop_offset: (100.0, 50.0),
        };
        let mut inp = input(
            vec![
                60.0, 70.0, 160.0, 170.0, 0.9, 0.0, 60.0, 70.0, 0.01, 160.0, 170.0, 0.8,
            ],
            vec![1, 1, 12],
            transform,
        );
        inp.end2end = true;
        let (boxes, keypoints) = postprocess_pose(&inp);
        let boxes = boxes.unwrap();
        assert_eq!(boxes.len(), 1);
        assert_eq!(
            boxes.data.row(0).to_vec(),
            vec![200.0, 150.0, 400.0, 350.0, 0.9, 0.0]
        );
        let keypoints = keypoints.unwrap();
        assert_eq!(keypoints.data[[0, 0]], 200.0);
        assert_eq!(keypoints.data[[0, 1]], 150.0);
        assert_eq!(keypoints.data[[0, 2]], 0.01);
    }

    #[test]
    fn end2end_respects_max_det_and_validates_class() {
        let mut rows = Vec::new();
        for (score, class) in [(0.9, 3.0), (0.8, 0.0), (0.7, 0.0)] {
            rows.extend_from_slice(&[
                0.0, 0.0, 10.0, 10.0, score, class, 1.0, 2.0, 0.1, 3.0, 4.0, 0.2,
            ]);
        }
        let mut inp = input(
            rows,
            vec![1, 3, 12],
            Transform::identity(Dims::new(640, 640)),
        );
        inp.end2end = true;
        inp.nms.max_det = 1;
        let (boxes, _) = postprocess_pose(&inp);
        let boxes = boxes.unwrap();
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes.data[[0, 4]], 0.8);
    }

    #[test]
    fn end2end_does_not_run_nms() {
        let row = [
            0.0, 0.0, 100.0, 100.0, 0.9, 0.0, 1.0, 2.0, 0.1, 3.0, 4.0, 0.2,
        ];
        let mut output = row.to_vec();
        output.extend_from_slice(&row);
        let mut inp = input(
            output,
            vec![1, 2, 12],
            Transform::identity(Dims::new(640, 640)),
        );
        inp.end2end = true;
        let (boxes, keypoints) = postprocess_pose(&inp);
        assert_eq!(boxes.unwrap().len(), 2);
        assert_eq!(keypoints.unwrap().len(), 2);
    }

    #[test]
    fn end2end_accepts_feature_major_data_with_row_major_shape() {
        let row = [
            10.0, 20.0, 110.0, 220.0, 0.9, 0.0, 30.0, 40.0, 0.1, 50.0, 60.0, 0.8,
        ];
        let low = [
            0.0, 0.0, 10.0, 10.0, 0.01, 0.0, 1.0, 2.0, 0.1, 3.0, 4.0, 0.2,
        ];
        let mut inp = input(
            end2end_feature_major(&[row, low]),
            vec![1, 2, 12],
            Transform::identity(Dims::new(640, 640)),
        );
        inp.end2end = true;

        let (boxes, keypoints) = postprocess_pose(&inp);
        let boxes = boxes.unwrap();
        assert_eq!(boxes.len(), 1);
        assert_eq!(
            boxes.data.row(0).to_vec(),
            vec![10.0, 20.0, 110.0, 220.0, 0.9, 0.0]
        );
        let keypoints = keypoints.unwrap();
        assert_eq!(keypoints.data[[0, 0]], 30.0);
        assert_eq!(keypoints.data[[0, 5]], 0.8);
    }

    #[test]
    fn end2end_rejects_scores_outside_probability_range() {
        let rows = vec![
            0.0, 0.0, 100.0, 100.0, 4900.0, 0.0, 1.0, 2.0, 0.1, 3.0, 4.0, 0.2,
        ];
        let mut inp = input(
            rows,
            vec![1, 1, 12],
            Transform::identity(Dims::new(640, 640)),
        );
        inp.end2end = true;
        let (boxes, keypoints) = postprocess_pose(&inp);
        assert!(boxes.is_none());
        assert!(keypoints.is_none());
    }

    #[test]
    fn invalid_tensors_are_rejected_without_panic() {
        for (output, shape, end2end) in [
            (vec![0.0; 10], vec![1, 11, 1], false),
            (vec![0.0; 12], vec![1, 12, 1], true),
            (vec![0.0; 12], vec![2, 1, 12], true),
        ] {
            let mut inp = input(output, shape, Transform::identity(Dims::new(640, 640)));
            inp.end2end = end2end;
            let outcome = std::panic::catch_unwind(|| postprocess_pose(&inp));
            assert!(outcome.is_ok());
            let (boxes, keypoints) = outcome.unwrap();
            assert!(boxes.is_none());
            assert!(keypoints.is_none());
        }
    }
}
