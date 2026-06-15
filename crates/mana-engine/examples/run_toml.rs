//! Run a pipeline from a TOML config file.
//!
//! ```sh
//! cargo run --example run_toml --features video -- \
//!   --config ../configs/i7_irisxe_seg.toml --max-frames 10
//! ```

use clap::Parser;
use std::path::PathBuf;

use mana_engine::build_from_toml;

#[derive(Parser, Debug)]
#[command(name = "run_toml", about = "Run pipeline from TOML config")]
struct Args {
    /// Path to the TOML configuration file
    #[arg(short, long)]
    config: PathBuf,

    /// Maximum frames to process (0 = all)
    #[arg(long, default_value = "0")]
    max_frames: usize,

    /// Maximum wall-clock seconds to run (0 = unlimited)
    #[arg(long, default_value = "0")]
    max_seconds: u64,

    /// Run with dedicated postprocess worker thread (pipelined mode)
    #[arg(long)]
    pipelined: bool,

    /// Emit structured JSON log lines to stdout (one event per frame
    /// plus engine spans).  Pipe to `tee log.jsonl` or to Vector /
    /// Promtail for Loki ingest.  Human-readable status stays on stderr.
    #[arg(long)]
    log_json: bool,

    /// PLC-style node identifier — used as the publisher id for
    /// `mana/{pulse,events,detections,poses,segments}/<node_id>` topics.
    /// Defaults to `MANA_NODE_ID` env or `{hostname}-{pid}`.
    #[arg(long)]
    node_id: Option<String>,

    /// Activate the embedded mana-pulse observatory.  When `pulse-bus`
    /// is also compiled in, snapshots are published every
    /// `--pulse-interval-ms` milliseconds.
    #[arg(long)]
    pulse: bool,

    /// Snapshot interval for `--pulse` (ms). Ignored without `--pulse`.
    #[arg(long, default_value = "1000")]
    pulse_interval_ms: u64,

    /// Publish post-NMS detections on `mana/detections/<node_id>`.
    #[arg(long)]
    bus_detections: bool,

    /// Publish pose boxes and 17 COCO keypoints on `mana/poses/<node_id>`.
    #[arg(long)]
    bus_poses: bool,

    /// Publish segmentation polygons on `mana/segments/<node_id>`.
    #[arg(long)]
    bus_segments: bool,

    /// Publish raw RGB8 frames on `mana/frames/<node_id>`.  HEAVY:
    /// pre-allocates a ~50 MB SHM segment per camera.  Throttle with
    /// `--bus-frames-every-n`.
    #[arg(long)]
    bus_frames: bool,

    /// Publish every Nth frame on `mana/frames/<node_id>`.  Default 5
    /// (≈6 fps at 30 fps source).  Ignored without `--bus-frames`.
    #[arg(long, default_value = "5")]
    bus_frames_every_n: u32,

    /// Publish per-detection 224×224 RGB8 crops on
    /// `mana/crops/<node_id>`.  Up to 32 crops/frame; no rate-limit
    /// (detection-gated).
    #[arg(long)]
    bus_crops: bool,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let env_filter =
        tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());

    if args.log_json {
        tracing_subscriber::fmt()
            .json()
            .with_current_span(true)
            .with_span_list(false)
            .with_target(true)
            .with_writer(std::io::stdout)
            .with_env_filter(env_filter)
            .try_init()
            .ok();
    } else {
        tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .try_init()
            .ok();
    }

    let max_frames = if args.max_frames > 0 {
        args.max_frames
    } else {
        usize::MAX
    };
    let deadline = if args.max_seconds > 0 {
        Some(std::time::Instant::now() + std::time::Duration::from_secs(args.max_seconds))
    } else {
        None
    };

    if !args.config.exists() {
        anyhow::bail!("config not found: {}", args.config.display());
    }

    let (mut pipeline, cfg) = build_from_toml(&args.config).map_err(|e| anyhow::anyhow!("{e}"))?;

    // Resolve the node id once: --node-id > MANA_NODE_ID > hostname-pid.
    #[cfg(any(
        feature = "pulse",
        feature = "bus-detections",
        feature = "bus-poses",
        feature = "bus-segments",
        feature = "bus-frames",
        feature = "bus-crops"
    ))]
    let node_id = args
        .node_id
        .clone()
        .or_else(|| std::env::var("MANA_NODE_ID").ok())
        .unwrap_or_else(|| {
            let host = std::env::var("HOSTNAME").unwrap_or_else(|_| "host".into());
            let pid = std::process::id();
            format!("{host}-{pid}")
        });

    #[cfg(feature = "pulse")]
    if args.pulse {
        pipeline
            .enable_pulse(&node_id, args.pulse_interval_ms)
            .map_err(|e| anyhow::anyhow!("enable_pulse: {e}"))?;
        eprintln!(
            "pulse: publishing mana/pulse/{node_id} every {} ms",
            args.pulse_interval_ms
        );
    }
    #[cfg(not(feature = "pulse"))]
    if args.pulse {
        anyhow::bail!("--pulse passed but mana-engine was built without the `pulse` feature");
    }

    #[cfg(feature = "bus-detections")]
    if args.bus_detections {
        pipeline
            .enable_bus_detections(&node_id)
            .map_err(|e| anyhow::anyhow!("enable_bus_detections: {e}"))?;
        eprintln!("bus: publishing mana/detections/{node_id}");
    }

    #[cfg(feature = "bus-poses")]
    if args.bus_poses {
        pipeline
            .enable_bus_poses(&node_id)
            .map_err(|e| anyhow::anyhow!("enable_bus_poses: {e}"))?;
        eprintln!("bus: publishing mana/poses/{node_id}");
    }
    #[cfg(not(feature = "bus-poses"))]
    if args.bus_poses {
        anyhow::bail!(
            "--bus-poses passed but mana-engine was built without the `bus-poses` feature"
        );
    }
    #[cfg(not(feature = "bus-detections"))]
    if args.bus_detections {
        anyhow::bail!(
            "--bus-detections passed but mana-engine was built without the `bus-detections` feature"
        );
    }

    #[cfg(feature = "bus-segments")]
    if args.bus_segments {
        pipeline
            .enable_bus_segments(&node_id)
            .map_err(|e| anyhow::anyhow!("enable_bus_segments: {e}"))?;
        eprintln!("bus: publishing mana/segments/{node_id}");
    }
    #[cfg(not(feature = "bus-segments"))]
    if args.bus_segments {
        anyhow::bail!(
            "--bus-segments passed but mana-engine was built without the `bus-segments` feature"
        );
    }

    #[cfg(feature = "bus-frames")]
    if args.bus_frames {
        pipeline
            .enable_bus_frames(&node_id, args.bus_frames_every_n)
            .map_err(|e| anyhow::anyhow!("enable_bus_frames: {e}"))?;
        eprintln!(
            "bus: publishing mana/frames/{node_id} every {} frame(s)",
            args.bus_frames_every_n
        );
    }
    #[cfg(not(feature = "bus-frames"))]
    if args.bus_frames {
        anyhow::bail!(
            "--bus-frames passed but mana-engine was built without the `bus-frames` feature"
        );
    }

    #[cfg(feature = "bus-crops")]
    if args.bus_crops {
        pipeline
            .enable_bus_crops(&node_id)
            .map_err(|e| anyhow::anyhow!("enable_bus_crops: {e}"))?;
        eprintln!("bus: publishing mana/crops/{node_id}");
    }
    #[cfg(not(feature = "bus-crops"))]
    if args.bus_crops {
        anyhow::bail!(
            "--bus-crops passed but mana-engine was built without the `bus-crops` feature"
        );
    }

    eprintln!(
        "config: source={}::{}  model={}  infer={}::{}  conf={} iou={}",
        cfg.source.source_type,
        cfg.source.path.as_deref().unwrap_or("(rtsp)"),
        cfg.model.name,
        cfg.inference.backend,
        cfg.inference.device,
        cfg.postprocess.confidence,
        cfg.postprocess.iou,
    );

    let task = pipeline.task();
    let imgsz = pipeline.input_size();
    let nclasses = pipeline.num_classes();
    eprintln!("loaded: task={task:?} imgsz={imgsz:?} classes={nclasses}");
    for branch in &cfg.branches {
        eprintln!(
            "loaded branch: id={} model={} backend={} device={}",
            branch.id, branch.model.name, branch.inference.backend, branch.inference.device
        );
    }

    if cfg.output.save || cfg.output.save_json {
        let base = std::path::Path::new(&cfg.output.dir);
        eprintln!("saving to {}/{{annotated,json}}", base.display());
    }

    let total_start = std::time::Instant::now();
    let mut done = 0usize;

    let mode = if args.pipelined {
        "pipelined"
    } else {
        "streaming"
    };
    eprintln!("running: mode={mode} max_frames={max_frames}");

    macro_rules! frame_callback {
        () => {
            |results: mana_core::Results,
             frame: &mana_engine::Frame,
             annotator: &mut dyn mana_engine::Annotator| {
                done += 1;

                if cfg.output.save || cfg.output.save_json {
                    let base = std::path::Path::new(&cfg.output.dir);
                    let img_dir = base.join("annotated");
                    let json_dir = base.join("json");
                    let _ = std::fs::create_dir_all(&img_dir);
                    let _ = std::fs::create_dir_all(&json_dir);
                    let name = format!("frame_{done:06}");
                    if cfg.output.save {
                        let mut annotated = frame.image.clone();
                        annotator.draw(&mut annotated, &results);
                        let _ = annotated.save(img_dir.join(format!("{name}.jpg")));
                    }
                    if cfg.output.save_json {
                        let stem =
                            std::path::Path::new(&name).file_stem().unwrap_or(std::ffi::OsStr::new("output"));
                        let precision = if cfg.model.precision == "fp16" { "FP16" } else { "FP32" };
                        let json = mana_core::build_annotation_json(
                            &results,
                            task.as_str(),
                            &cfg.model.name,
                            &cfg.inference.device,
                            precision,
                        );
                        let _ = std::fs::write(json_dir.join(stem).with_extension("json"), &json);
                    }
                }

                let n_box = results.boxes.as_ref().map_or(0, |b| b.len());
                let n_poly = results.polygons.as_ref().map_or(0, |p| p.items.len());
                let n_pose = results.keypoints.as_ref().map_or(0, |k| k.len())
                    + results
                        .branches
                        .iter()
                        .filter_map(|branch| branch.results.keypoints.as_ref())
                        .map(|keypoints| keypoints.len())
                        .sum::<usize>();
                let pre_ms = results.speed.preprocess_ms.unwrap_or(0.0);
                let inf_ms = results.speed.inference_ms.unwrap_or(0.0);
                let post_ms = results.speed.postprocess_ms.unwrap_or(0.0);
                let total_ms = results.speed.total_ms().unwrap_or(0.0);

                tracing::info!(
                    target: "mana.frame",
                    frame = done,
                    boxes = n_box,
                    polygons = n_poly,
                    pose = n_pose,
                    pre_ms,
                    inf_ms,
                    post_ms,
                    total_ms,
                    path = %frame.meta.path,
                    "frame"
                );

                if done >= max_frames {
                    return std::ops::ControlFlow::Break(());
                }
                if let Some(dl) = deadline {
                    if std::time::Instant::now() >= dl {
                        return std::ops::ControlFlow::Break(());
                    }
                }
                std::ops::ControlFlow::Continue(())
            }
        };
    }

    if args.pipelined {
        pipeline.run_pipelined(frame_callback!())?;
    } else {
        pipeline.run_streaming(frame_callback!())?;
    }

    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
    let avg_ms = total_ms / done.max(1) as f64;
    let avg_fps = done as f64 / (total_ms / 1000.0).max(0.001);
    eprintln!("done: {done} frames in {total_ms:.0}ms ({avg_ms:.1}ms avg, {avg_fps:.1}fps avg)",);

    Ok(())
}
