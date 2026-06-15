//! Pipeline engine — orchestrates source → preprocess → infer → postprocess → draw.

use crate::backends::SessionBackend;
use crate::config::CropConfig;
use crate::metrics as mn;
use crate::traits::{Annotator, Frame, FrameSource, InferBackend, InferOutput, Postprocessor};
use image::DynamicImage;
use mana_core::{
    format_detections, BranchResults, InferenceConfig, ManaError, ModelMetadata, NmsParams,
    Results, Speed, Task,
};
use mana_models::ManaSession;
use mana_postprocess::PostprocessInput;
use std::ops::ControlFlow;
use std::sync::{mpsc, Arc};
use tracing::trace_span;

/// Sentinal source used when no frame source is configured (predict_frame only).
struct NoSource;

impl FrameSource for NoSource {
    fn next_frame(&mut self) -> Result<Option<Frame>, ManaError> {
        Err(ManaError::config(
            "no source: use predict_frame() instead of run_streaming()",
        ))
    }
}

/// End-to-end pipeline: source → preprocess → infer → postprocess → annotate.
pub struct Pipeline<B: InferBackend, P: Postprocessor> {
    source: Box<dyn FrameSource>,
    infer_backend: B,
    postprocessor: P,
    annotator: Box<dyn Annotator>,
    infer_cfg: InferenceConfig,
    names: Arc<[String]>,
    crop: Option<CropConfig>,
    inference_branches: Vec<InferenceBranch>,
    output_sink: Option<crate::sink::AsyncOutputSink>,

    #[cfg(feature = "pulse-bus")]
    #[allow(dead_code)]
    pulse_ticker: Option<mana_pulse::SnapshotTicker>,

    #[cfg(feature = "bus-detections")]
    detection_publisher: Option<crate::bus_publisher::DetectionPublisher>,

    #[cfg(feature = "bus-poses")]
    pose_publisher: Option<crate::bus_publisher::PosePublisher>,

    #[cfg(feature = "bus-segments")]
    segment_publisher: Option<crate::bus_publisher::SegmentPublisher>,

    #[cfg(feature = "bus-frames")]
    frame_publisher: Option<crate::bus_publisher::FramePublisher>,

    #[cfg(feature = "bus-frames")]
    frames_every_n: u32,

    #[cfg(feature = "bus-crops")]
    crop_publisher: Option<crate::bus_publisher::CropPublisher>,
}

struct InferenceBranch {
    id: String,
    backend: Box<dyn InferBackend>,
    nms: NmsParams,
    device: String,
    precision: String,
}

/// Owned inference + frame data sent to the postprocess worker.
struct PostprocessJob {
    input: PostprocessInput,
    branches: Vec<BranchPostprocessJob>,
    pre_ms: f64,
    inf_ms: f64,
    frame: Frame,
    crop_rect: Option<mana_core::CropRect>,
}

struct BranchPostprocessJob {
    id: String,
    task: Task,
    model_name: String,
    device: String,
    precision: String,
    input: PostprocessInput,
    pre_ms: f64,
    inf_ms: f64,
}

/// Finished frame returned from the postprocess worker.
struct PipelinedFrame {
    results: Results,
    frame: Frame,
}

/// Raw inference output before postprocessing.
struct InferFrameResult {
    tensors: Vec<Vec<f32>>,
    shapes: Vec<Vec<usize>>,
    transform: mana_preprocess::Transform,
    inference_shape: mana_core::Dims,
    pre_ms: f64,
    inf_ms: f64,
    crop_rect: Option<mana_core::CropRect>,
    branches: Vec<BranchInferFrameResult>,
}

struct BranchInferFrameResult {
    id: String,
    metadata: ModelMetadata,
    names: Arc<[String]>,
    nms: NmsParams,
    device: String,
    precision: String,
    tensors: Vec<Vec<f32>>,
    shapes: Vec<Vec<usize>>,
    inf_ms: f64,
}

impl InferFrameResult {
    /// Take output tensors and shapes by non-destructive move, leaving
    /// empty vectors behind.
    fn take_outputs(&mut self) -> (Vec<f32>, Vec<usize>, Option<Vec<f32>>, Option<Vec<usize>>) {
        let output = if self.tensors.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut self.tensors[0])
        };
        let output_shape = if self.shapes.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut self.shapes[0])
        };
        let protos_data = if self.tensors.len() > 1 {
            Some(std::mem::take(&mut self.tensors[1]))
        } else {
            None
        };
        let protos_shape = if self.shapes.len() > 1 {
            Some(std::mem::take(&mut self.shapes[1]))
        } else {
            None
        };
        (output, output_shape, protos_data, protos_shape)
    }
}

impl BranchInferFrameResult {
    fn into_postprocess_job(
        mut self,
        transform: mana_preprocess::Transform,
        inference_shape: mana_core::Dims,
        path: &str,
        pre_ms: f64,
    ) -> BranchPostprocessJob {
        let output = self
            .tensors
            .get_mut(0)
            .map(std::mem::take)
            .unwrap_or_default();
        let output_shape = self
            .shapes
            .get_mut(0)
            .map(std::mem::take)
            .unwrap_or_default();
        let protos_data = self.tensors.get_mut(1).map(std::mem::take);
        let protos_shape = self.shapes.get_mut(1).map(std::mem::take);
        let task = self.metadata.task;
        let model_name = self.metadata.model_name.clone();
        BranchPostprocessJob {
            id: self.id,
            task,
            model_name,
            device: self.device,
            precision: self.precision,
            input: PostprocessInput {
                output,
                output_shape,
                task,
                end2end: self.metadata.end2end,
                kpt_shape: self.metadata.kpt_shape,
                nm: self.metadata.nm,
                protos_data,
                protos_shape,
                transform,
                inference_shape,
                nms: self.nms,
                names: self.names,
                path: path.to_owned(),
            },
            pre_ms,
            inf_ms: self.inf_ms,
        }
    }
}

fn process_branch_job(
    job: BranchPostprocessJob,
    crop_rect: Option<mana_core::CropRect>,
) -> BranchResults {
    let inference_shape = job.input.inference_shape;
    let started = std::time::Instant::now();
    let mut results = mana_postprocess::postprocess(job.input);
    let post_ms = started.elapsed().as_secs_f64() * 1000.0;
    results.speed = Speed {
        preprocess_ms: Some(job.pre_ms),
        inference_ms: Some(job.inf_ms),
        postprocess_ms: Some(post_ms),
    };
    results.inference_shape = inference_shape;
    results.crop_rect = crop_rect;
    BranchResults {
        id: job.id,
        task: job.task,
        model_name: job.model_name,
        device: job.device,
        precision: job.precision,
        results: Box::new(results),
    }
}

impl<B: InferBackend, P: Postprocessor> Pipeline<B, P> {
    /// Create a new pipeline with the given components.
    #[must_use]
    pub fn new(
        source: Box<dyn FrameSource>,
        infer_backend: B,
        postprocessor: P,
        annotator: Box<dyn Annotator>,
        nms: NmsParams,
        crop: Option<CropConfig>,
    ) -> Self {
        let names = Arc::from(infer_backend.metadata().names.as_slice());
        let infer_cfg = InferenceConfig::from_nms(nms);

        Self {
            source,
            infer_backend,
            postprocessor,
            annotator,
            infer_cfg,
            names,
            crop,
            inference_branches: Vec::new(),
            output_sink: None,
            #[cfg(feature = "pulse-bus")]
            pulse_ticker: None,
            #[cfg(feature = "bus-detections")]
            detection_publisher: None,
            #[cfg(feature = "bus-poses")]
            pose_publisher: None,
            #[cfg(feature = "bus-segments")]
            segment_publisher: None,
            #[cfg(feature = "bus-frames")]
            frame_publisher: None,
            #[cfg(feature = "bus-frames")]
            frames_every_n: 1,
            #[cfg(feature = "bus-crops")]
            crop_publisher: None,
        }
    }

    /// Add an inference branch that consumes the same preprocessed tensor as
    /// the primary model. Branches run concurrently and keep independent
    /// postprocessing results.
    pub fn add_inference_branch(
        &mut self,
        id: impl Into<String>,
        backend: Box<dyn InferBackend>,
        nms: NmsParams,
        device: impl Into<String>,
        precision: impl Into<String>,
    ) -> Result<(), ManaError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(ManaError::config("inference branch id cannot be empty"));
        }
        if self.inference_branches.iter().any(|branch| branch.id == id) {
            return Err(ManaError::config(format!(
                "duplicate inference branch id '{id}'"
            )));
        }
        let primary_shape = self.infer_backend.metadata().imgsz;
        let branch_shape = backend.metadata().imgsz;
        if branch_shape != primary_shape {
            return Err(ManaError::config(format!(
                "inference branch '{id}' input {:?} does not match primary input {:?}; shared preprocessing requires equal shapes",
                branch_shape, primary_shape
            )));
        }
        self.inference_branches.push(InferenceBranch {
            id,
            backend,
            nms,
            device: device.into(),
            precision: precision.into(),
        });
        Ok(())
    }

    /// Create a pipeline without a source (for per-frame `predict_frame` use)
    /// Run preprocess + infer and return raw tensors with timing.
    fn infer_frame(&mut self, image: &DynamicImage) -> Result<InferFrameResult, ManaError> {
        let original_w = image.width();
        let original_h = image.height();

        // Resolve the crop rect from the configured aspect ratio
        let crop_rect: Option<mana_core::CropRect> = match self.crop {
            Some(c) => {
                let (cx, cy, cw, ch) =
                    mana_preprocess::compute_crop(original_w, original_h, c.aspect[0], c.aspect[1])
                        .ok_or_else(|| ManaError::config("crop: zero aspect ratio"))?;
                Some(mana_core::CropRect {
                    x: cx,
                    y: cy,
                    w: cw,
                    h: ch,
                })
            }
            None => None,
        };

        // Crop the image (zero-copy when no crop configured)
        let cropped_storage;
        let proc_image: &DynamicImage = if let Some(ref cr) = crop_rect {
            cropped_storage = image.crop_imm(cr.x, cr.y, cr.w, cr.h);
            &cropped_storage
        } else {
            image
        };

        let _span = trace_span!("infer_frame", w = original_w, h = original_h).entered();

        let t0 = std::time::Instant::now();
        let pre_span = trace_span!(parent: &_span, "preprocess").entered();
        let mut pr = self.infer_backend.preprocess(proc_image).inspect_err(|_| {
            mn::stage_error(mn::stage::PREPROCESS);
        })?;
        let pre_ms = t0.elapsed().as_secs_f64() * 1000.0;
        drop(pre_span);
        mn::stage_ms(mn::stage::PREPROCESS, pre_ms);

        // Patch the coordinate transform so postprocess maps back to
        // the original (uncropped) image.
        if let Some(ref cr) = crop_rect {
            pr.transform.orig_shape = mana_core::Dims::new(original_h, original_w);
            pr.transform.crop_offset = (cr.x as f32, cr.y as f32);
        }

        let input_data = &pr.data;
        let t1 = std::time::Instant::now();
        let inf_span = trace_span!(parent: &_span, "inference_fanout").entered();
        let primary_backend = &mut self.infer_backend;
        let branches = &mut self.inference_branches;
        let (primary_output, branch_outputs) = std::thread::scope(|scope| {
            let handles: Vec<_> = branches
                .iter_mut()
                .map(|branch| {
                    let id = branch.id.clone();
                    scope.spawn(move || {
                        let started = std::time::Instant::now();
                        let output = branch.backend.infer(input_data);
                        (id, output, started.elapsed().as_secs_f64() * 1000.0)
                    })
                })
                .collect();

            let primary_output = primary_backend.infer(input_data);
            let mut outputs = Vec::with_capacity(handles.len());
            for handle in handles {
                outputs.push(
                    handle
                        .join()
                        .map_err(|_| ManaError::Inference("inference branch panicked".into()))?,
                );
            }
            Ok::<_, ManaError>((primary_output?, outputs))
        })
        .inspect_err(|_| mn::stage_error(mn::stage::INFERENCE))?;
        let inf_ms = t1.elapsed().as_secs_f64() * 1000.0;
        drop(inf_span);
        mn::stage_ms(mn::stage::INFERENCE, inf_ms);

        let InferOutput { tensors, shapes } = primary_output;
        let mut branch_results = Vec::with_capacity(branch_outputs.len());
        for (branch, (id, output, branch_inf_ms)) in
            self.inference_branches.iter().zip(branch_outputs)
        {
            let output =
                output.map_err(|error| ManaError::Inference(format!("branch '{id}': {error}")))?;
            let metadata = branch.backend.metadata().clone();
            branch_results.push(BranchInferFrameResult {
                id,
                names: Arc::from(metadata.names.as_slice()),
                metadata,
                nms: branch.nms.clone(),
                device: branch.device.clone(),
                precision: branch.precision.clone(),
                tensors: output.tensors,
                shapes: output.shapes,
                inf_ms: branch_inf_ms,
            });
        }

        let inference_shape = pr.wh;

        Ok(InferFrameResult {
            tensors,
            shapes,
            transform: pr.transform,
            inference_shape,
            pre_ms,
            inf_ms,
            crop_rect,
            branches: branch_results,
        })
    }

    /// Run inference on a single frame.
    pub fn predict_frame(
        &mut self,
        image: &DynamicImage,
        path: &str,
    ) -> Result<Results, ManaError> {
        let ifr = self.infer_frame(image)?;
        let metadata = self.infer_backend.metadata().clone();

        let mut ifr = ifr;
        let (output, output_shape, protos_data, protos_shape) = ifr.take_outputs();

        let post_input = PostprocessInput {
            output,
            output_shape,
            task: metadata.task,
            end2end: metadata.end2end,
            kpt_shape: metadata.kpt_shape,
            nm: metadata.nm,
            protos_data,
            protos_shape,
            transform: ifr.transform,
            inference_shape: ifr.inference_shape,
            nms: NmsParams::from(&self.infer_cfg),
            names: self.names.clone(),
            path: path.to_owned(),
        };

        let t0 = std::time::Instant::now();
        let post_span = trace_span!("postprocess").entered();
        let mut results = self.postprocessor.process(post_input);
        let post_ms = t0.elapsed().as_secs_f64() * 1000.0;
        drop(post_span);
        mn::stage_ms(mn::stage::POSTPROCESS, post_ms);
        let n_det = results.boxes.as_ref().map(|b| b.len() as u64).unwrap_or(0);
        mn::detections(n_det);

        results.speed = Speed {
            preprocess_ms: Some(ifr.pre_ms),
            inference_ms: Some(ifr.inf_ms),
            postprocess_ms: Some(post_ms),
        };
        results.inference_shape = ifr.inference_shape;
        results.crop_rect = ifr.crop_rect;
        results.branches = ifr
            .branches
            .drain(..)
            .map(|branch| {
                let job = branch.into_postprocess_job(
                    ifr.transform,
                    ifr.inference_shape,
                    path,
                    ifr.pre_ms,
                );
                process_branch_job(job, ifr.crop_rect)
            })
            .collect();

        Ok(results)
    }

    /// Run over all frames synchronously (infer → postprocess → callback).
    ///
    /// See [`run_pipelined`](Self::run_pipelined) for the concurrent version.
    pub fn run_streaming(
        &mut self,
        mut callback: impl FnMut(Results, &Frame, &mut dyn Annotator) -> ControlFlow<()>,
    ) -> Result<(), ManaError> {
        for _idx in 0u32.. {
            let t0 = std::time::Instant::now();
            let frame = match self.source.next_frame().inspect_err(|_| {
                mn::stage_error(mn::stage::DECODE);
            })? {
                Some(f) => f,
                None => break,
            };
            mn::stage_ms(mn::stage::DECODE, t0.elapsed().as_secs_f64() * 1000.0);
            mn::frame_produced();

            let results = self.predict_frame(&frame.image, &frame.meta.path)?;

            if self
                .log_and_callback(results, &mut callback, frame)
                .is_break()
            {
                break;
            }
        }

        Ok(())
    }

    /// Run over all frames with a dedicated postprocess worker thread.
    ///
    /// While frame N+1 decodes and infers on the main thread, frame N is
    /// postprocessed concurrently on the worker.  The callback and annotator
    /// stay on the main thread.
    pub fn run_pipelined(
        &mut self,
        mut callback: impl FnMut(Results, &Frame, &mut dyn Annotator) -> ControlFlow<()>,
    ) -> Result<(), ManaError> {
        let (job_tx, job_rx) = mpsc::channel::<PostprocessJob>();
        let (frame_tx, frame_rx) = mpsc::channel::<PipelinedFrame>();

        let handle = std::thread::spawn(move || {
            while let Ok(job) = job_rx.recv() {
                let inference_shape = job.input.inference_shape;
                let pre_ms = job.pre_ms;
                let inf_ms = job.inf_ms;
                let frame = job.frame;

                let t0 = std::time::Instant::now();
                let _span = trace_span!("postprocess_worker", idx = frame.meta.index).entered();
                let mut results = mana_postprocess::postprocess(job.input);
                let post_ms = t0.elapsed().as_secs_f64() * 1000.0;
                mn::stage_ms(mn::stage::POSTPROCESS, post_ms);
                let n_det = results.boxes.as_ref().map(|b| b.len() as u64).unwrap_or(0);
                mn::detections(n_det);

                results.speed = Speed {
                    preprocess_ms: Some(pre_ms),
                    inference_ms: Some(inf_ms),
                    postprocess_ms: Some(post_ms),
                };
                results.inference_shape = inference_shape;
                results.crop_rect = job.crop_rect;
                results.branches = job
                    .branches
                    .into_iter()
                    .map(|branch| process_branch_job(branch, job.crop_rect))
                    .collect();

                if frame_tx.send(PipelinedFrame { results, frame }).is_err() {
                    break;
                }
            }
        });

        for idx in 0u32.. {
            let t0 = std::time::Instant::now();
            let frame = match self.source.next_frame().inspect_err(|_| {
                mn::stage_error(mn::stage::DECODE);
            })? {
                Some(f) => f,
                None => break,
            };
            mn::stage_ms(mn::stage::DECODE, t0.elapsed().as_secs_f64() * 1000.0);
            mn::frame_produced();

            let job = self.build_job(frame)?;

            if idx > 0 {
                let pipelined = frame_rx
                    .recv()
                    .map_err(|_| ManaError::config("postprocess worker died"))?;
                if self
                    .log_and_callback(pipelined.results, &mut callback, pipelined.frame)
                    .is_break()
                {
                    drop(job_tx);
                    let _ = handle.join();
                    return Ok(());
                }
            }

            job_tx
                .send(job)
                .map_err(|_| ManaError::config("postprocess worker died"))?;
        }

        drop(job_tx);

        for pipelined in frame_rx {
            if self
                .log_and_callback(pipelined.results, &mut callback, pipelined.frame)
                .is_break()
            {
                break;
            }
        }

        let _ = handle.join();
        Ok(())
    }

    fn build_job(&mut self, frame: Frame) -> Result<PostprocessJob, ManaError> {
        let ifr = self.infer_frame(&frame.image)?;
        let metadata = self.infer_backend.metadata().clone();

        let mut ifr = ifr;
        let (output, output_shape, protos_data, protos_shape) = ifr.take_outputs();

        let input = PostprocessInput {
            output,
            output_shape,
            task: metadata.task,
            end2end: metadata.end2end,
            kpt_shape: metadata.kpt_shape,
            nm: metadata.nm,
            protos_data,
            protos_shape,
            transform: ifr.transform,
            inference_shape: ifr.inference_shape,
            nms: NmsParams::from(&self.infer_cfg),
            names: self.names.clone(),
            path: frame.meta.path.clone(),
        };

        let branches = ifr
            .branches
            .drain(..)
            .map(|branch| {
                branch.into_postprocess_job(
                    ifr.transform,
                    ifr.inference_shape,
                    &frame.meta.path,
                    ifr.pre_ms,
                )
            })
            .collect();

        Ok(PostprocessJob {
            input,
            branches,
            pre_ms: ifr.pre_ms,
            inf_ms: ifr.inf_ms,
            frame,
            crop_rect: ifr.crop_rect,
        })
    }

    fn log_and_callback(
        &mut self,
        results: Results,
        callback: &mut impl FnMut(Results, &Frame, &mut dyn Annotator) -> ControlFlow<()>,
        frame: Frame,
    ) -> ControlFlow<()> {
        // Best-effort publish detections / frame / crops — drops silently
        // if the per-publisher queue is full so the pipeline never
        // back-pressures on the bus.
        self.emit_detections(&results, frame.meta.index);
        self.emit_poses(&results, frame.meta.index);
        self.emit_segments(&results, frame.meta.index);
        self.emit_frame(&frame);
        self.emit_crops(&frame, &results);

        let (pre, inf, post) = results.speed.unwrap_or_defaults();
        let crop_str = match results.crop_rect {
            Some(ref c) => format!(" crop:{}×{}+{}+{}", c.w, c.h, c.x, c.y),
            None => String::new(),
        };
        tracing::debug!(
            "{:>4} — {:>4}×{:<4}{} {:6.1}ms pre + {:6.1}ms inf + {:6.1}ms post | {}",
            frame.meta.index,
            results.orig_shape.w,
            results.orig_shape.h,
            crop_str,
            pre,
            inf,
            post,
            format_detections(&results),
        );

        let annotator = &mut *self.annotator;
        callback(results, &frame, annotator)
    }

    /// Enable the embedded `mana-pulse` observatory and start publishing
    /// snapshots to `mana/pulse/{node_id}` over the bus every
    /// `interval_ms` milliseconds.
    #[cfg(feature = "pulse-bus")]
    pub fn enable_pulse(
        &mut self,
        node_id: impl Into<String>,
        interval_ms: u64,
    ) -> Result<(), ManaError> {
        let cfg = mana_pulse::Config {
            node_id: node_id.into(),
            ..Default::default()
        };
        let _ = mana_pulse::start(cfg);
        let ticker = mana_pulse::SnapshotTicker::start(std::time::Duration::from_millis(
            interval_ms.max(50),
        ))
        .map_err(|e| ManaError::config(format!("pulse ticker: {e}")))?;
        self.pulse_ticker = Some(ticker);
        Ok(())
    }

    /// Initialise the embedded observatory without bus publishing.  Use
    /// when only the HTTP debug endpoint or in-process queries are needed.
    #[cfg(all(feature = "pulse", not(feature = "pulse-bus")))]
    pub fn enable_pulse(
        &mut self,
        node_id: impl Into<String>,
        _interval_ms: u64,
    ) -> Result<(), ManaError> {
        let cfg = mana_pulse::Config {
            node_id: node_id.into(),
            ..Default::default()
        };
        let _ = mana_pulse::start(cfg);
        Ok(())
    }

    /// Publish post-NMS detections to `mana/detections/{node_id}` for
    /// every processed frame.  Best-effort: messages are dropped if the
    /// publish queue is full, never block the pipeline.
    #[cfg(feature = "bus-detections")]
    pub fn enable_bus_detections(&mut self, node_id: impl Into<String>) -> Result<(), ManaError> {
        let pub_ = crate::bus_publisher::DetectionPublisher::start(node_id.into(), 8)
            .map_err(|e| ManaError::config(format!("detection publisher: {e}")))?;
        self.detection_publisher = Some(pub_);
        Ok(())
    }

    #[cfg(feature = "bus-detections")]
    fn emit_detections(&self, results: &Results, frame_index: u32) {
        if let Some(pubsh) = self.detection_publisher.as_ref() {
            let msg = crate::bus_bridge::results_to_detection_msg(results, frame_index);
            pubsh.try_send(msg);
        }
    }

    #[cfg(not(feature = "bus-detections"))]
    #[inline]
    fn emit_detections(&self, _results: &Results, _frame_index: u32) {}

    /// Publish boxes and 17 COCO keypoints to `mana/poses/{node_id}` for
    /// every processed frame, including frames with zero poses.
    #[cfg(feature = "bus-poses")]
    pub fn enable_bus_poses(&mut self, node_id: impl Into<String>) -> Result<(), ManaError> {
        let publisher = crate::bus_publisher::PosePublisher::start(node_id.into(), 8)
            .map_err(|error| ManaError::config(format!("pose publisher: {error}")))?;
        self.pose_publisher = Some(publisher);
        Ok(())
    }

    #[cfg(feature = "bus-poses")]
    fn emit_poses(&self, results: &Results, frame_index: u32) {
        if let Some(publisher) = self.pose_publisher.as_ref() {
            let msg = pose_results_for_bus(results).map_or_else(
                || crate::bus_bridge::results_to_pose_msg(results, frame_index),
                |pose| crate::bus_bridge::results_to_pose_msg(pose, frame_index),
            );
            publisher.try_send(msg);
        }
    }

    #[cfg(not(feature = "bus-poses"))]
    #[inline]
    fn emit_poses(&self, _results: &Results, _frame_index: u32) {}

    /// Publish segmentation polygons to `mana/segments/{node_id}` for
    /// every processed frame, including frames with zero segments.
    #[cfg(feature = "bus-segments")]
    pub fn enable_bus_segments(&mut self, node_id: impl Into<String>) -> Result<(), ManaError> {
        let publisher = crate::bus_publisher::SegmentPublisher::start(node_id.into(), 8)
            .map_err(|error| ManaError::config(format!("segment publisher: {error}")))?;
        self.segment_publisher = Some(publisher);
        Ok(())
    }

    #[cfg(feature = "bus-segments")]
    fn emit_segments(&self, results: &Results, frame_index: u32) {
        if let Some(publisher) = self.segment_publisher.as_ref() {
            let msg = segment_results_for_bus(results).map_or_else(
                || crate::bus_bridge::results_to_segment_msg(results, frame_index),
                |segment| crate::bus_bridge::results_to_segment_msg(segment, frame_index),
            );
            publisher.try_send(msg);
        }
    }

    #[cfg(not(feature = "bus-segments"))]
    #[inline]
    fn emit_segments(&self, _results: &Results, _frame_index: u32) {}

    /// Publish raw RGB8 frames to `mana/frames/{node_id}`.  Each frame is
    /// roughly 6 MB so this is rate-limited by `every_n` — only frames
    /// whose `meta.index` is divisible by `every_n` are sent.  A value of
    /// `1` means publish every frame; `5` at 30 fps yields 6 fps over the
    /// wire (~37 MB/s) which a single iceoryx2 SHM segment can sustain.
    #[cfg(feature = "bus-frames")]
    pub fn enable_bus_frames(
        &mut self,
        node_id: impl Into<String>,
        every_n: u32,
    ) -> Result<(), ManaError> {
        let pub_ = crate::bus_publisher::FramePublisher::start(node_id.into(), 2)
            .map_err(|e| ManaError::config(format!("frame publisher: {e}")))?;
        self.frame_publisher = Some(pub_);
        self.frames_every_n = every_n.max(1);
        Ok(())
    }

    #[cfg(feature = "bus-frames")]
    fn emit_frame(&self, frame: &Frame) {
        let Some(pubsh) = self.frame_publisher.as_ref() else {
            return;
        };
        if frame.meta.index % self.frames_every_n != 0 {
            return;
        }
        let job = crate::bus_bridge::frame_to_frame_job(frame);
        pubsh.try_send(job);
    }

    #[cfg(not(feature = "bus-frames"))]
    #[inline]
    fn emit_frame(&self, _frame: &Frame) {}

    /// Publish per-detection 224×224 RGB8 crops to `mana/crops/{node_id}`.
    /// Skipped on frames with no detections.  Up to [`MAX_CROPS`] crops
    /// per frame; excess detections are dropped with a warning.
    ///
    /// [`MAX_CROPS`]: mana_bus::payload::MAX_CROPS
    #[cfg(feature = "bus-crops")]
    pub fn enable_bus_crops(&mut self, node_id: impl Into<String>) -> Result<(), ManaError> {
        let pub_ = crate::bus_publisher::CropPublisher::start(node_id.into(), 2)
            .map_err(|e| ManaError::config(format!("crop publisher: {e}")))?;
        self.crop_publisher = Some(pub_);
        Ok(())
    }

    #[cfg(feature = "bus-crops")]
    fn emit_crops(&self, frame: &Frame, results: &Results) {
        let Some(pubsh) = self.crop_publisher.as_ref() else {
            return;
        };
        let n = results.boxes.as_ref().map_or(0, |b| b.len());
        if n == 0 {
            return;
        }
        let job = crate::bus_bridge::results_to_crop_batch_job(frame, results);
        pubsh.try_send(job);
    }

    #[cfg(not(feature = "bus-crops"))]
    #[inline]
    fn emit_crops(&self, _frame: &Frame, _results: &Results) {}

    /// Enable async output: subsequent `save_output` calls dispatch image
    /// encoding + disk write to a dedicated worker thread, returning
    /// immediately once annotation is done.
    ///
    /// `capacity` bounds the queue depth (back-pressure): the producer
    /// blocks once it's full, so peak memory stays predictable.
    /// Reasonable defaults: 4–16 for live pipelines, larger for batch.
    pub fn enable_async_output(&mut self, capacity: usize) {
        self.output_sink = Some(crate::sink::AsyncOutputSink::start(capacity));
    }

    /// Wait for any pending async writes to drain. Idempotent.
    /// Called automatically when the pipeline is dropped.
    pub fn flush_output(&mut self) {
        if let Some(mut sink) = self.output_sink.take() {
            sink.flush();
        }
    }

    /// Save annotated frame + JSON to `{dir}/annotated/` and `{dir}/json/`.
    ///
    /// If [`enable_async_output`](Self::enable_async_output) was called,
    /// the disk write runs on a worker thread; this call only blocks on
    /// annotation and the queue back-pressure.
    pub fn save_output(
        &mut self,
        results: &Results,
        frame: &Frame,
        output_dir: &str,
    ) -> Result<(), ManaError> {
        let base = std::path::Path::new(output_dir);
        let img_dir = base.join("annotated");
        let json_dir = base.join("json");
        std::fs::create_dir_all(&img_dir)
            .map_err(|e| ManaError::io(format!("mkdir {img_dir:?}: {e}")))?;
        std::fs::create_dir_all(&json_dir)
            .map_err(|e| ManaError::io(format!("mkdir {json_dir:?}: {e}")))?;

        let name = frame_filename(&frame.meta.path, frame.meta.index as usize);
        let mut img = frame.image.clone();
        let t_ann = std::time::Instant::now();
        self.annotator.draw(&mut img, results);
        mn::stage_ms(mn::stage::ANNOTATE, t_ann.elapsed().as_secs_f64() * 1000.0);

        let stem = std::path::Path::new(&name)
            .file_stem()
            .unwrap_or(std::ffi::OsStr::new("output"))
            .to_os_string();
        let metadata = self.infer_backend.metadata();
        let precision = if self.infer_cfg.resolve_half(metadata) {
            "FP16"
        } else {
            "FP32"
        };
        let json = mana_core::build_annotation_json(
            results,
            metadata.task.as_str(),
            &metadata.model_name,
            "openvino",
            precision,
        );

        let image_path = img_dir.join(&name);
        let json_path = json_dir.join(&stem).with_extension("json");

        if let Some(sink) = self.output_sink.as_ref() {
            sink.submit(crate::sink::OutputJob {
                image: img,
                image_path,
                json,
                json_path,
            })?;
            return Ok(());
        }

        let t_save = std::time::Instant::now();
        img.save(&image_path).map_err(|e| {
            mn::stage_error(mn::stage::SAVE);
            ManaError::io(format!("save annotated: {e}"))
        })?;
        std::fs::write(&json_path, &json).map_err(|e| {
            mn::stage_error(mn::stage::SAVE);
            ManaError::io(format!("save json: {e}"))
        })?;
        mn::stage_ms(mn::stage::SAVE, t_save.elapsed().as_secs_f64() * 1000.0);

        Ok(())
    }

    /// Model task type (detect, segment, pose).
    pub fn task(&self) -> Task {
        self.infer_backend.metadata().task
    }

    /// Model input dimensions `(height, width)`.
    pub fn input_size(&self) -> mana_core::Dims {
        self.infer_backend.metadata().imgsz
    }

    /// Number of classes in the model.
    pub fn num_classes(&self) -> usize {
        self.infer_backend.metadata().names.len()
    }

    /// Full model metadata.
    pub fn model_metadata(&self) -> &mana_core::ModelMetadata {
        self.infer_backend.metadata()
    }

    /// Mutable access to the annotator (for use in callbacks alongside run_streaming).
    pub fn annotator_mut(&mut self) -> &mut dyn Annotator {
        self.annotator.as_mut()
    }

    /// Build a JSON annotation string for a single result.
    #[must_use]
    pub fn build_json(&self, results: &Results) -> String {
        let m = self.infer_backend.metadata();
        let precision = if m.half { "FP16" } else { "FP32" };
        mana_core::build_annotation_json(
            results,
            m.task.as_str(),
            &m.model_name,
            "openvino",
            precision,
        )
    }
}

// ── SessionBackend convenience constructors ─────────────────────

impl Pipeline<SessionBackend, crate::postprocessors::DefaultPostprocessor> {
    /// Create a pipeline from a session with default postprocessor and annotator.
    pub fn from_session(session: ManaSession, nms: NmsParams) -> Self {
        Self::from_session_with(
            session,
            crate::postprocessors::DefaultPostprocessor,
            Box::new(mana_viz::Annotator::new()),
            nms,
        )
    }
}

impl<P: Postprocessor> Pipeline<SessionBackend, P> {
    /// Create a pipeline from a session with a custom postprocessor.
    pub fn from_session_with(
        session: ManaSession,
        postprocessor: P,
        annotator: Box<dyn Annotator>,
        nms: NmsParams,
    ) -> Self {
        let backend = SessionBackend::new(session);
        let names = Arc::from(backend.metadata().names.as_slice());
        let infer_cfg = InferenceConfig::new()
            .with_confidence(nms.confidence_threshold)
            .with_iou(nms.iou_threshold)
            .with_max_det(nms.max_det);

        Self {
            source: Box::new(NoSource),
            infer_backend: backend,
            postprocessor,
            annotator,
            infer_cfg,
            names,
            crop: None,
            inference_branches: Vec::new(),
            output_sink: None,
            #[cfg(feature = "pulse-bus")]
            pulse_ticker: None,
            #[cfg(feature = "bus-detections")]
            detection_publisher: None,
            #[cfg(feature = "bus-poses")]
            pose_publisher: None,
            #[cfg(feature = "bus-segments")]
            segment_publisher: None,
            #[cfg(feature = "bus-frames")]
            frame_publisher: None,
            #[cfg(feature = "bus-frames")]
            frames_every_n: 1,
            #[cfg(feature = "bus-crops")]
            crop_publisher: None,
        }
    }
}

// ── helpers ──────────────────────────────────────────────────────

fn frame_filename(path: &str, idx: usize) -> String {
    let stem = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("frame");
    if stem.parse::<u64>().is_ok() || stem.starts_with("frame") {
        format!("frame_{idx:06}.jpg")
    } else {
        format!("{stem}.jpg")
    }
}

#[cfg(feature = "bus-poses")]
fn pose_results_for_bus(results: &Results) -> Option<&Results> {
    if results.keypoints.is_some() {
        Some(results)
    } else {
        results
            .branches
            .iter()
            .find(|branch| branch.task == Task::Pose)
            .map(|branch| branch.results.as_ref())
    }
}

#[cfg(feature = "bus-segments")]
fn segment_results_for_bus(results: &Results) -> Option<&Results> {
    if results.polygons.is_some() {
        Some(results)
    } else {
        results
            .branches
            .iter()
            .find(|branch| branch.task == Task::Segment)
            .map(|branch| branch.results.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    #[derive(Default)]
    struct InferenceProbe {
        active: AtomicUsize,
        max_active: AtomicUsize,
        pointers: Mutex<Vec<usize>>,
    }

    struct ProbeBackend {
        metadata: ModelMetadata,
        probe: Arc<InferenceProbe>,
    }

    impl InferBackend for ProbeBackend {
        fn infer(&mut self, input_tensor: &[f32]) -> Result<InferOutput, ManaError> {
            self.probe
                .pointers
                .lock()
                .unwrap()
                .push(input_tensor.as_ptr() as usize);
            let active = self.probe.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.probe.max_active.fetch_max(active, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(50));
            self.probe.active.fetch_sub(1, Ordering::SeqCst);
            Ok(InferOutput {
                tensors: vec![Vec::new()],
                shapes: vec![vec![1, 0, 0]],
            })
        }

        fn metadata(&self) -> &ModelMetadata {
            &self.metadata
        }
    }

    fn metadata(task: Task, name: &str) -> ModelMetadata {
        let mut metadata = ModelMetadata::new(task, mana_core::Dims::new(64, 64));
        metadata.model_name = name.into();
        if task == Task::Pose {
            metadata.kpt_shape = Some((17, 3));
            metadata.names = vec!["person".into()];
        }
        metadata
    }

    #[test]
    fn branches_share_preprocessed_slice_and_infer_concurrently() {
        let probe = Arc::new(InferenceProbe::default());
        let primary = ProbeBackend {
            metadata: metadata(Task::Segment, "segment"),
            probe: probe.clone(),
        };
        let mut pipeline = Pipeline::new(
            Box::new(NoSource),
            primary,
            crate::postprocessors::DefaultPostprocessor,
            Box::new(mana_viz::Annotator::new()),
            NmsParams::default(),
            None,
        );
        pipeline
            .add_inference_branch(
                "pose",
                Box::new(ProbeBackend {
                    metadata: metadata(Task::Pose, "pose"),
                    probe: probe.clone(),
                }),
                NmsParams::default(),
                "cpu",
                "FP32",
            )
            .unwrap();

        let image = DynamicImage::new_rgb8(64, 64);
        let results = pipeline.predict_frame(&image, "test.jpg").unwrap();
        let pointers = probe.pointers.lock().unwrap();
        assert_eq!(pointers.len(), 2);
        assert_eq!(pointers[0], pointers[1]);
        assert_eq!(probe.max_active.load(Ordering::SeqCst), 2);
        assert_eq!(results.branches.len(), 1);
        assert_eq!(results.branches[0].task, Task::Pose);
    }

    #[cfg(feature = "bus-poses")]
    #[test]
    fn pose_bus_uses_pose_branch_when_primary_has_no_keypoints() {
        let shape = mana_core::Dims::new(480, 640);
        let mut primary = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        let mut pose = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        pose.keypoints = Some(mana_core::results::Keypoints::new(
            ndarray::Array2::zeros((1, 17 * 3)),
            shape,
            17,
        ));
        primary.branches.push(BranchResults {
            id: "pose".into(),
            task: Task::Pose,
            model_name: "yolo26s-pose".into(),
            device: "GPU".into(),
            precision: "FP16".into(),
            results: Box::new(pose),
        });

        let selected = pose_results_for_bus(&primary).unwrap();
        assert!(std::ptr::eq(selected, primary.branches[0].results.as_ref()));
    }

    #[cfg(feature = "bus-poses")]
    #[test]
    fn pose_bus_prefers_primary_pose_results() {
        let shape = mana_core::Dims::new(480, 640);
        let mut primary = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        primary.keypoints = Some(mana_core::results::Keypoints::new(
            ndarray::Array2::zeros((1, 17 * 3)),
            shape,
            17,
        ));
        primary.branches.push(BranchResults {
            id: "pose".into(),
            task: Task::Pose,
            model_name: "yolo26s-pose".into(),
            device: "GPU".into(),
            precision: "FP16".into(),
            results: Box::new(Results::new(
                shape,
                "test.jpg".into(),
                Arc::from(vec!["person".into()]),
            )),
        });

        let selected = pose_results_for_bus(&primary).unwrap();
        assert!(std::ptr::eq(selected, &primary));
    }

    #[cfg(feature = "bus-segments")]
    #[test]
    fn segment_bus_uses_segment_branch_when_primary_has_no_polygons() {
        let shape = mana_core::Dims::new(480, 640);
        let mut primary = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        let mut segment = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        segment.polygons = Some(mana_core::results::Polygons::new(Vec::new(), shape));
        primary.branches.push(BranchResults {
            id: "segment".into(),
            task: Task::Segment,
            model_name: "yolo26s-seg".into(),
            device: "GPU".into(),
            precision: "FP16".into(),
            results: Box::new(segment),
        });

        let selected = segment_results_for_bus(&primary).unwrap();
        assert!(std::ptr::eq(selected, primary.branches[0].results.as_ref()));
    }

    #[cfg(feature = "bus-segments")]
    #[test]
    fn segment_bus_prefers_primary_segment_results() {
        let shape = mana_core::Dims::new(480, 640);
        let mut primary = Results::new(shape, "test.jpg".into(), Arc::from(vec!["person".into()]));
        primary.polygons = Some(mana_core::results::Polygons::new(Vec::new(), shape));
        primary.branches.push(BranchResults {
            id: "segment".into(),
            task: Task::Segment,
            model_name: "yolo26s-seg".into(),
            device: "GPU".into(),
            precision: "FP16".into(),
            results: Box::new(Results::new(
                shape,
                "test.jpg".into(),
                Arc::from(vec!["person".into()]),
            )),
        });

        let selected = segment_results_for_bus(&primary).unwrap();
        assert!(std::ptr::eq(selected, &primary));
    }
}
