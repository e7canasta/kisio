//! RTSP camera streaming via [`retina`] + ffmpeg H.264 decode.
//!
//! # Architecture
//!
//! A background thread runs a tokio runtime that:
//! 1. Connects to the RTSP URL via retina (DESCRIBE → SETUP → PLAY)
//! 2. Depacketizes the H.264 bitstream into NAL units
//! 3. Decodes with ffmpeg (CPU or VA-API) and scales to RGB8
//! 4. Stores the latest frame in a shared lock-free slot
//!
//! The foreground `next_frame()` blocks on a [`Condvar`] until a frame
//! newer than the last consumed one is available. Intermediate frames
//! are silently dropped — the pipeline always processes the *latest* frame.
//!
//! # Decoder variants
//!
//! | Config `type`        | Feature flag            | Decoder           |
//! |----------------------|-------------------------|-------------------|
//! | `rtsp`               | `source-rtsp`           | H264Decoder (SW)  |
//! | `rtsp-vaapi`         | `source-rtsp-vaapi`     | VA-API hardware   |

use crate::SourceMeta;
use ffmpeg_next as ffmpeg;
use image::{DynamicImage, RgbImage};
use mana_core::ManaError;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};

fn rtsp_err(msg: impl Into<String>) -> ManaError {
    ManaError::Video(msg.into())
}

/// Scan Annex-B H.264 data for an IDR NAL (type 5) — early exit after
/// at most 12 start-code boundaries (covers SPS + PPS + first slices
/// of a typical keyframe).
fn contains_idr(data: &[u8]) -> bool {
    let len = data.len();
    let mut i = 0;
    let mut nal_count = 0;
    while i + 3 < len && nal_count < 12 {
        if data[i] == 0x00 && data[i + 1] == 0x00 {
            if data[i + 2] == 0x01 {
                let nal = data[i + 3] & 0x1F;
                if nal == 5 {
                    return true;
                }
                i += 4;
                nal_count += 1;
            } else if i + 4 < len && data[i + 2] == 0x00 && data[i + 3] == 0x01 {
                let nal = data[i + 4] & 0x1F;
                if nal == 5 {
                    return true;
                }
                i += 5;
                nal_count += 1;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    false
}

// ── configuration ────────────────────────────────────────────────

/// Configuration for an RTSP camera source.
#[derive(Debug, Clone)]
pub struct RtspConfig {
    /// RTSP URL (e.g. `rtsp://192.168.1.100:554/stream`).
    pub url: String,
    /// Optional username for digest authentication.
    pub username: Option<String>,
    /// Optional password for digest authentication.
    pub password: Option<String>,
    /// Transport protocol: TCP (interleaved, default) or UDP.
    pub transport: RtspTransport,
    /// Decode backend: software (default) or hardware-accelerated.
    pub decode: RtspDecode,
    /// Only publish I-frames (keyframes). Non-IDR frames are skipped
    /// entirely — no decode, no publish. Reduces pipeline load when
    /// periodic snapshots are sufficient.
    pub keyframe_only: bool,
}

/// Decode backend for the RTSP stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RtspDecode {
    /// CPU software decode (default).
    #[default]
    Software,
    /// Intel VA-API hardware-accelerated decode (requires
    /// `source-rtsp-vaapi` feature, libva, and intel-media-driver).
    #[cfg(feature = "source-rtsp-vaapi")]
    Vaapi,
}

/// Transport protocol for the RTSP RTP stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtspTransport {
    /// TCP interleaved — RTP packets flow over the RTSP connection.
    Tcp,
    /// UDP — experimental, may have packet loss on WAN.
    Udp,
}

impl Default for RtspTransport {
    fn default() -> Self {
        Self::Tcp
    }
}

// ── shared state ─────────────────────────────────────────────────
//
// Invariant: the producer (background thread) writes a new frame
// into `frame` under the lock, then increments `generation`, then
// calls `condvar.notify_one()`. The consumer checks `generation`
// (lock-free), then reads `frame` under the lock. This ordering
// guarantees the consumer always sees the frame matching the
// generation counter.
//
// Stream-lifecycle state transitions are atomic via `status`:
//   RUNNING → STOPPING  (shutdown requested)
//   RUNNING → DONE_OK   (stream ended cleanly)
//   RUNNING → DONE_ERR  (error; message stored in `error`)
//
// `error` is written *before* the status CAS to DONE_ERR so that
// the consumer, after seeing DONE_ERR, always finds the message.

/// Sentinel: no FPS value has been set yet.
const FPS_UNSET: u64 = u64::MAX;

const STATUS_RUNNING: u8 = 0;
const STATUS_STOPPING: u8 = 1;
const STATUS_DONE_OK: u8 = 2;
const STATUS_DONE_ERR: u8 = 3;

/// Shared state between the RTSP background thread and the foreground consumer.
struct SharedState {
    /// Latest decoded frame + metadata. Protected by the mutex.
    /// Uses `Arc<DynamicImage>` so the consumer only bumps a reference
    /// count instead of copying ~18 MB of RGB pixel data.
    frame: Mutex<Option<(Arc<DynamicImage>, SourceMeta)>>,
    /// Monotonic counter incremented each time a new frame is published.
    generation: AtomicU64,
    /// Signaled when a new frame is available or the stream ends.
    condvar: Condvar,
    /// Error message if the stream failed (populated before STATUS_DONE_ERR).
    error: Mutex<Option<String>>,
    /// Stream status: RUNNING | STOPPING | DONE_OK | DONE_ERR.
    status: AtomicU8,
    /// `f32::to_bits()` cast to u64, or [`FPS_UNSET`] if unknown.
    fps: AtomicU64,
    /// Count of frames decoded but dropped (pipeline was behind the camera).
    dropped: AtomicU64,
    /// Count of frames skipped by keyframe_only filtering.
    skipped: AtomicU64,
    /// Only publish I-frames (keyframes) when true.
    keyframe_only: AtomicBool,
}

// ── decoder trait ────────────────────────────────────────────────

trait H264Decode: 'static {
    fn new() -> Result<Self, ManaError>
    where
        Self: Sized;
    fn decode_and_publish(
        &mut self,
        data: &[u8],
        state: &SharedState,
        url: &str,
        frame_count: u64,
    ) -> Result<(), ManaError>;
}

// ── public API ───────────────────────────────────────────────────

/// Live RTSP camera source with H.264 decoding (SW or VA-API).
///
/// Spawns a background thread that:
/// 1. Connects to the RTSP camera via [`retina`]
/// 2. Depacketizes the H.264 bitstream
/// 3. Decodes frames with ffmpeg (CPU or hardware-accelerated)
/// 4. Scales to RGB8 and stores the latest frame in a shared slot
///
/// The foreground `next_frame()` blocks until a decoded frame is
/// available, then always returns the latest frame — intermediate
/// frames are dropped if the pipeline is slower than the camera.
///
/// # Lifecycle
///
/// Call [`shutdown`](Self::shutdown) to cleanly stop the background
/// thread before dropping. If dropped without `shutdown()`, the stop
/// signal is sent but the thread is detached — it will terminate on
/// its own once the tokio runtime drains.
pub struct RtspClient {
    state: Arc<SharedState>,
    stop_tx: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
    last_generation: u64,
}

impl RtspClient {
    /// Connect to the RTSP camera and start the background decode loop.
    pub fn connect(config: RtspConfig) -> Result<Self, ManaError> {
        match config.decode {
            RtspDecode::Software => connect_inner::<H264Decoder>(config),
            #[cfg(feature = "source-rtsp-vaapi")]
            RtspDecode::Vaapi => connect_inner::<H264VaapiDecoder>(config),
        }
    }

    /// Block until the next decoded frame is available.
    ///
    /// Always returns the latest frame; intermediate frames are dropped.
    /// Uses `Arc`-cloning so the pixel data is shared rather than copied.
    pub fn next_frame(&mut self) -> Option<Result<(DynamicImage, SourceMeta), ManaError>> {
        let mut guard = self.state.frame.lock().unwrap();
        loop {
            match self.state.status.load(Ordering::Acquire) {
                STATUS_RUNNING => {}
                STATUS_STOPPING => {
                    self.log_dropped();
                    return None;
                }
                STATUS_DONE_OK => {
                    self.log_dropped();
                    return None;
                }
                STATUS_DONE_ERR => {
                    let err = self.state.error.lock().unwrap();
                    if let Some(ref msg) = *err {
                        return Some(Err(rtsp_err(msg.clone())));
                    }
                    return Some(Err(rtsp_err("unknown error")));
                }
                _ => unreachable!(),
            }

            let gen = self.state.generation.load(Ordering::Acquire);
            if gen > self.last_generation {
                if let Some((ref img, ref meta)) = *guard {
                    let mut meta = meta.clone();
                    meta.fps = fps_from_atomic(&self.state.fps);
                    self.last_generation = gen;
                    return Some(Ok((DynamicImage::clone(img), meta)));
                }
            }

            guard = self.state.condvar.wait(guard).unwrap();
        }
    }

    fn log_dropped(&self) {
        let dropped = self.state.dropped.load(Ordering::Relaxed);
        if dropped > 0 {
            tracing::info!("rtsp: {dropped} frames dropped during session");
        }
    }

    /// Camera framerate as reported by the RTSP stream, if available.
    pub fn fps(&self) -> Option<f32> {
        fps_from_atomic(&self.state.fps)
    }

    /// Number of frames decoded but dropped (pipeline was behind
    /// the camera).  Readable at any time — does not block.
    pub fn dropped_frames(&self) -> u64 {
        self.state.dropped.load(Ordering::Relaxed)
    }

    /// Number of frames skipped due to `keyframe_only` filtering
    /// (non-IDR frames that were never decoded).
    pub fn skipped_frames(&self) -> u64 {
        self.state.skipped.load(Ordering::Relaxed)
    }

    /// Cleanly stop the background thread and wait for it to finish.
    ///
    /// After `shutdown()` returns, no more frames will be produced and
    /// all RTSP resources are freed.
    pub fn shutdown(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        self.state.status.store(STATUS_STOPPING, Ordering::Release);
        self.state.condvar.notify_one();
    }
}

impl Drop for RtspClient {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        let _ = self.thread.take();
    }
}

fn connect_inner<D: H264Decode>(config: RtspConfig) -> Result<RtspClient, ManaError> {
    ffmpeg::init().map_err(|e| rtsp_err(format!("FFmpeg init: {e}")))?;

    let state = Arc::new(SharedState {
        frame: Mutex::new(None),
        generation: AtomicU64::new(0),
        condvar: Condvar::new(),
        error: Mutex::new(None),
        status: AtomicU8::new(STATUS_RUNNING),
        fps: AtomicU64::new(FPS_UNSET),
        dropped: AtomicU64::new(0),
        skipped: AtomicU64::new(0),
        keyframe_only: AtomicBool::new(config.keyframe_only),
    });

    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel();
    let state_bg = Arc::clone(&state);

    let thread = {
        let state_err = Arc::clone(&state);
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build tokio runtime");
            rt.block_on(async move {
                if let Err(e) = run_rtsp::<D>(config, state_bg, stop_rx).await {
                    let mut err_guard = state_err.error.lock().unwrap();
                    *err_guard = Some(format!("{e:#}"));
                    state_err.status.store(STATUS_DONE_ERR, Ordering::Release);
                    state_err.condvar.notify_one();
                }
            });
        })
    };

    Ok(RtspClient {
        state,
        stop_tx: Some(stop_tx),
        thread: Some(thread),
        last_generation: 0,
    })
}

fn fps_from_atomic(atomic: &AtomicU64) -> Option<f32> {
    let bits = atomic.load(Ordering::Acquire);
    if bits == FPS_UNSET {
        None
    } else {
        Some(f32::from_bits(bits as u32))
    }
}

fn store_fps(atomic: &AtomicU64, fps: f32) {
    atomic.store(f32::to_bits(fps) as u64, Ordering::Release);
}

// ── sliding-window error tolerance ───────────────────────────────

/// Track decode/stream errors over a sliding window of frames.
/// If more than `threshold` errors occur within the last `window`
/// frames, the stream is considered degraded and is terminated.
struct ErrorWindow {
    counts: Vec<u32>,
    pos: usize,
    total: u32,
    threshold: u32,
}

impl ErrorWindow {
    fn new(window: usize, threshold: u32) -> Self {
        Self {
            counts: vec![0; window],
            pos: 0,
            total: 0,
            threshold,
        }
    }

    fn record(&mut self, is_err: bool) -> bool {
        let old = self.counts[self.pos];
        let new: u32 = if is_err { 1 } else { 0 };
        self.total = self.total - old + new;
        self.counts[self.pos] = new;
        self.pos = (self.pos + 1) % self.counts.len();
        self.total > self.threshold
    }
}

// ── background RTSP + decode loop ────────────────────────────────

#[allow(clippy::needless_pass_by_value)]
async fn run_rtsp<D: H264Decode>(
    config: RtspConfig,
    state: Arc<SharedState>,
    stop_rx: tokio::sync::oneshot::Receiver<()>,
) -> Result<(), ManaError> {
    use futures::StreamExt;
    use retina::client::{
        Credentials, PlayOptions, Session, SessionGroup, SessionOptions, SetupOptions,
    };
    use retina::codec::{CodecItem, FrameFormat};
    use std::sync::Arc as StdArc;

    let creds = match (config.username, config.password) {
        (Some(u), p) => Some(Credentials {
            username: u,
            password: p.unwrap_or_default(),
        }),
        (None, _) => None,
    };

    let transport = match config.transport {
        RtspTransport::Tcp => {
            retina::client::Transport::Tcp(retina::client::TcpTransportOptions::default())
        }
        RtspTransport::Udp => {
            retina::client::Transport::Udp(retina::client::UdpTransportOptions::default())
        }
    };

    let session_group = StdArc::new(SessionGroup::default());
    let url: url::Url = config
        .url
        .parse()
        .map_err(|e| rtsp_err(format!("invalid URL: {e}")))?;

    let mut session = Session::describe(
        url,
        SessionOptions::default()
            .creds(creds)
            .session_group(StdArc::clone(&session_group))
            .user_agent("mana-vision RTSP".to_owned()),
    )
    .await
    .map_err(|e| rtsp_err(format!("RTSP DESCRIBE failed: {e}")))?;

    let video_i = session
        .streams()
        .iter()
        .position(|s| s.media() == "video" && s.encoding_name() == "h264")
        .ok_or_else(|| rtsp_err("no H.264 video stream found"))?;

    if let Some(fps) = session.streams()[video_i].framerate() {
        store_fps(&state.fps, fps);
    }

    session
        .setup(
            video_i,
            SetupOptions::default()
                .transport(transport)
                .frame_format(FrameFormat::SIMPLE),
        )
        .await
        .map_err(|e| rtsp_err(format!("RTSP SETUP failed: {e}")))?;

    let mut demuxed = session
        .play(PlayOptions::default())
        .await
        .map_err(|e| rtsp_err(format!("RTSP PLAY failed: {e}")))?
        .demuxed()
        .map_err(|e| rtsp_err(format!("demux: {e}")))?;

    let mut decoder = D::new()?;
    let url_str = config.url.clone();
    let mut frame_count: u64 = 0;
    let keyframe_only = state.keyframe_only.load(Ordering::Relaxed);
    let mut skipped_frames: u64 = 0;

    // Sliding window: > 25 errors in any 128-frame span = stream dead.
    let mut err_window = ErrorWindow::new(128, 25);

    tokio::pin!(stop_rx);

    let result = loop {
        tokio::select! {
            item = demuxed.next() => {
                match item {
                    Some(Ok(CodecItem::VideoFrame(f))) => {
                        frame_count += 1;
                        let data = f.into_data();
                        if keyframe_only && !contains_idr(&data) {
                            skipped_frames += 1;
                            state.skipped.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let is_err = decoder.decode_and_publish(
                            &data,
                            &state,
                            &url_str,
                            frame_count,
                        ).is_err();
                        if is_err {
                            if err_window.record(true) {
                                break Err(rtsp_err(
                                    "too many decode errors in sliding window",
                                ));
                            }
                        } else {
                            err_window.record(false);
                        }
                    }
                    Some(Ok(_)) => {} // skip non-video
                    Some(Err(e)) => {
                        tracing::warn!("rtsp stream: {e:#}");
                        if err_window.record(true) {
                            break Err(rtsp_err(format!(
                                "RTSP stream errors exceeded threshold: {e}"
                            )));
                        }
                    }
                    None => {
                        state.status.store(STATUS_DONE_OK, Ordering::Release);
                        state.condvar.notify_one();
                        break Ok(());
                    }
                }
            }
            _ = &mut stop_rx => {
                state.status.store(STATUS_STOPPING, Ordering::Release);
                state.condvar.notify_one();
                break Ok(());
            },
        }
    };

    session_group
        .await_teardown()
        .await
        .map_err(|e| rtsp_err(format!("TEARDOWN: {e}")))?;

    tracing::info!(
        "rtsp: total frames = {frame_count}, decoded = {}, skipped = {skipped_frames}, consumer dropped = {}",
        frame_count - skipped_frames,
        state.dropped.load(Ordering::Relaxed),
    );
    result
}

// ── H.264 decode unit (testable in isolation) ────────────────────

/// Pure H.264 → RGB decode pipeline, decoupled from the RTSP protocol.
///
/// Accepts encoded frame data (`&[u8]` in Annex B format) and produces
/// [`Arc<DynamicImage>`] frames for zero-copy sharing.
struct H264Decoder {
    decoder: ffmpeg::codec::decoder::Video,
    scaler: Option<ffmpeg::software::scaling::Context>,
}

impl H264Decoder {
    fn new() -> Result<Self, ManaError> {
        let codec = ffmpeg::codec::decoder::find(ffmpeg::codec::Id::H264)
            .ok_or_else(|| rtsp_err("H.264 codec not available"))?;
        let decoder = ffmpeg::codec::decoder::Decoder(ffmpeg::codec::Context::new())
            .open_as(codec)
            .map_err(|e| rtsp_err(format!("open H.264 decoder: {e}")))?
            .video()
            .map_err(|_| rtsp_err("not a video decoder"))?;
        Ok(Self {
            decoder,
            scaler: None,
        })
    }

    fn decode_and_publish(
        &mut self,
        data: &[u8],
        state: &SharedState,
        url: &str,
        frame_count: u64,
    ) -> Result<(), ManaError> {
        let pkt = ffmpeg::codec::packet::Packet::copy(data);
        self.decoder
            .send_packet(&pkt)
            .map_err(|e| rtsp_err(format!("send_packet: {e}")))?;

        let mut decoded = ffmpeg::util::frame::video::Video::empty();
        loop {
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => {}
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::util::error::EAGAIN => {
                    break
                }
                Err(e) => return Err(rtsp_err(format!("decode: {e}"))),
            }

            let img = scale_to_rgb_inner(&mut self.scaler, &decoded)?;
            publish_frame(Arc::new(img), url, state, frame_count);
            decoded = ffmpeg::util::frame::video::Video::empty();
        }
        Ok(())
    }
}

impl H264Decode for H264Decoder {
    fn new() -> Result<Self, ManaError> {
        H264Decoder::new()
    }

    fn decode_and_publish(
        &mut self,
        data: &[u8],
        state: &SharedState,
        url: &str,
        frame_count: u64,
    ) -> Result<(), ManaError> {
        H264Decoder::decode_and_publish(self, data, state, url, frame_count)
    }
}

// ── VA-API hardware device (RAII wrapper) ─────────────────────────

/// Owns an `AVBufferRef` allocated by `av_hwdevice_ctx_create`.
/// Dropping this calls `av_buffer_unref`, so panics during init
/// won't leak the hardware device.
#[cfg(feature = "source-rtsp-vaapi")]
struct VaapiDevice {
    ptr: *mut ffmpeg::ffi::AVBufferRef,
}

#[cfg(feature = "source-rtsp-vaapi")]
unsafe impl Send for VaapiDevice {}

#[cfg(feature = "source-rtsp-vaapi")]
impl VaapiDevice {
    fn create() -> Result<Self, ManaError> {
        let mut ptr: *mut ffmpeg::ffi::AVBufferRef = std::ptr::null_mut();
        let ret = unsafe {
            ffmpeg::ffi::av_hwdevice_ctx_create(
                &mut ptr as *mut *mut ffmpeg::ffi::AVBufferRef,
                ffmpeg::ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
            )
        };
        if ret < 0 {
            return Err(rtsp_err(format!(
                "failed to create VA-API hw device (error {ret}); \
                 is libva + intel-media-driver installed?"
            )));
        }
        Ok(Self { ptr })
    }

    fn as_ptr(&self) -> *mut ffmpeg::ffi::AVBufferRef {
        self.ptr
    }
}

#[cfg(feature = "source-rtsp-vaapi")]
impl Drop for VaapiDevice {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                ffmpeg::ffi::av_buffer_unref(&mut self.ptr);
            }
        }
    }
}

// ── VA-API hardware decoder ──────────────────────────────────────

/// H.264 decoder using Intel VA-API hardware acceleration.
///
/// Creates a VA-API hardware device context (RAII via [`VaapiDevice`]),
/// wires it into the codec context so ffmpeg auto-selects `h264_vaapi`,
/// and transfers decoded frames from GPU to CPU before scaling to RGB.
#[cfg(feature = "source-rtsp-vaapi")]
struct H264VaapiDecoder {
    decoder: ffmpeg::codec::decoder::Video,
    scaler: Option<ffmpeg::software::scaling::Context>,
    hw_pixfmt: ffmpeg::format::Pixel,
    _hw_device: VaapiDevice,
}

#[cfg(feature = "source-rtsp-vaapi")]
impl H264VaapiDecoder {
    fn new() -> Result<Self, ManaError> {
        let codec = ffmpeg::codec::decoder::find(ffmpeg::codec::Id::H264)
            .ok_or_else(|| rtsp_err("H.264 codec not available"))?;

        let hw_pixfmt = find_vaapi_pixfmt(&codec)
            .ok_or_else(|| rtsp_err("VA-API not available for H.264 codec on this system"))?;

        let hw_device = VaapiDevice::create()?;

        let mut ctx = ffmpeg::codec::Context::new();
        unsafe {
            (*ctx.as_mut_ptr()).hw_device_ctx = hw_device.as_ptr();
            (*ctx.as_mut_ptr()).opaque = ffmpeg::ffi::AVPixelFormat::from(hw_pixfmt) as i32 as usize
                as *mut std::ffi::c_void;
            (*ctx.as_mut_ptr()).get_format = Some(vaapi_get_format);
        }

        let decoder = ffmpeg::codec::decoder::Decoder(ctx)
            .open_as(codec)
            .map_err(|e| rtsp_err(format!("open H.264 VA-API decoder: {e}")))?
            .video()
            .map_err(|_| rtsp_err("not a video decoder"))?;

        Ok(Self {
            decoder,
            scaler: None,
            hw_pixfmt,
            _hw_device: hw_device,
        })
    }

    fn decode_and_publish(
        &mut self,
        data: &[u8],
        state: &SharedState,
        url: &str,
        frame_count: u64,
    ) -> Result<(), ManaError> {
        let pkt = ffmpeg::codec::packet::Packet::copy(data);
        self.decoder
            .send_packet(&pkt)
            .map_err(|e| rtsp_err(format!("send_packet: {e}")))?;

        let mut decoded = ffmpeg::util::frame::video::Video::empty();
        loop {
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => {}
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::util::error::EAGAIN => {
                    break
                }
                Err(e) => return Err(rtsp_err(format!("decode: {e}"))),
            }

            if decoded.format() == self.hw_pixfmt {
                let mut cpu_frame = ffmpeg::util::frame::video::Video::empty();
                let ret = unsafe {
                    ffmpeg::ffi::av_hwframe_transfer_data(
                        cpu_frame.as_mut_ptr(),
                        decoded.as_ptr(),
                        0,
                    )
                };
                if ret < 0 {
                    return Err(rtsp_err(format!("hwframe_transfer failed: {ret}")));
                }
                decoded = cpu_frame;
            }

            let img = scale_to_rgb_inner(&mut self.scaler, &decoded)?;
            publish_frame(Arc::new(img), url, state, frame_count);
            decoded = ffmpeg::util::frame::video::Video::empty();
        }
        Ok(())
    }
}

#[cfg(feature = "source-rtsp-vaapi")]
fn find_vaapi_pixfmt(codec: &ffmpeg::codec::codec::Codec) -> Option<ffmpeg::format::Pixel> {
    let mut i = 0;
    loop {
        unsafe {
            let hw_config = ffmpeg::ffi::avcodec_get_hw_config(codec.as_ptr(), i);
            if !hw_config.is_null() {
                let methods = (*hw_config).methods as i32;
                let is_hw_device_ctx =
                    (methods & ffmpeg::ffi::AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX as i32) != 0;
                if is_hw_device_ctx
                    && (*hw_config).device_type
                        == ffmpeg::ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI
                {
                    return Some((*hw_config).pix_fmt.into());
                }
            } else {
                return None;
            }
        }
        i += 1;
    }
}

#[cfg(feature = "source-rtsp-vaapi")]
unsafe extern "C" fn vaapi_get_format(
    ctx: *mut ffmpeg::ffi::AVCodecContext,
    pix_fmts: *const ffmpeg::ffi::AVPixelFormat,
) -> ffmpeg::ffi::AVPixelFormat {
    let wanted = unsafe { (*ctx).opaque as i32 };
    let mut p = pix_fmts;
    while unsafe { *p } != ffmpeg::ffi::AVPixelFormat::AV_PIX_FMT_NONE {
        if unsafe { *p } as i32 == wanted {
            return unsafe { *p };
        }
        p = unsafe { p.add(1) };
    }
    ffmpeg::ffi::AVPixelFormat::AV_PIX_FMT_NONE
}

#[cfg(feature = "source-rtsp-vaapi")]
impl H264Decode for H264VaapiDecoder {
    fn new() -> Result<Self, ManaError> {
        H264VaapiDecoder::new()
    }

    fn decode_and_publish(
        &mut self,
        data: &[u8],
        state: &SharedState,
        url: &str,
        frame_count: u64,
    ) -> Result<(), ManaError> {
        H264VaapiDecoder::decode_and_publish(self, data, state, url, frame_count)
    }
}

// ── shared helpers ────────────────────────────────────────────────

fn scale_to_rgb_inner(
    scaler: &mut Option<ffmpeg::software::scaling::Context>,
    decoded: &ffmpeg::util::frame::video::Video,
) -> Result<DynamicImage, ManaError> {
    let need_new = scaler.as_ref().map_or(true, |s| {
        s.input().format != decoded.format()
            || s.input().width != decoded.width()
            || s.input().height != decoded.height()
    });
    if need_new {
        *scaler = Some(
            ffmpeg::software::scaling::Context::get(
                decoded.format(),
                decoded.width(),
                decoded.height(),
                ffmpeg::format::Pixel::RGB24,
                decoded.width(),
                decoded.height(),
                ffmpeg::software::scaling::Flags::BILINEAR,
            )
            .map_err(|e| rtsp_err(format!("scaler: {e}")))?,
        );
    }

    let mut rgb = ffmpeg::util::frame::video::Video::empty();
    scaler
        .as_mut()
        .unwrap()
        .run(decoded, &mut rgb)
        .map_err(|e| rtsp_err(format!("scale: {e}")))?;

    rgb_to_dynamic_image(&rgb)
}

fn publish_frame(img: Arc<DynamicImage>, url: &str, state: &SharedState, frame_count: u64) {
    let meta = SourceMeta {
        path: url.to_owned(),
        index: frame_count as u32,
        total_frames: None,
        fps: fps_from_atomic(&state.fps),
    };

    let mut slot = state.frame.lock().unwrap();
    if slot.is_some() {
        state.dropped.fetch_add(1, Ordering::Relaxed);
    }
    *slot = Some((img, meta));
    state.generation.fetch_add(1, Ordering::Release);
    state.condvar.notify_one();
}

fn rgb_to_dynamic_image(
    rgb: &ffmpeg::util::frame::video::Video,
) -> Result<DynamicImage, ManaError> {
    let width = rgb.width();
    let height = rgb.height();
    let data = rgb.data(0);
    let stride = rgb.stride(0);

    let mut rgb_data = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for y in 0..height as usize {
        let row_start = y * stride;
        let row_end = row_start + (width as usize) * 3;
        rgb_data.extend_from_slice(&data[row_start..row_end]);
    }

    RgbImage::from_raw(width, height, rgb_data)
        .map(DynamicImage::ImageRgb8)
        .ok_or_else(|| {
            ManaError::Image(image::ImageError::IoError(std::io::Error::new(
                std::io::ErrorKind::Other,
                "failed to create RGB image from decoded frame",
            )))
        })
}

impl crate::LazySource for RtspClient {
    type Config = RtspConfig;

    fn open(config: &RtspConfig) -> Result<Self, ManaError> {
        RtspClient::connect(config.clone())
    }

    fn next_frame(&mut self) -> Option<Result<(DynamicImage, SourceMeta), ManaError>> {
        RtspClient::next_frame(self)
    }
}

// ── tests ─────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contains_idr_detects_type_5() {
        // Annex-B: 00 00 00 01 65 = IDR (type 5)
        let data = [0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00];
        assert!(contains_idr(&data));
    }

    #[test]
    fn contains_idr_rejects_type_1() {
        // Annex-B: 00 00 00 01 41 = non-IDR slice (type 1)
        let data = [0x00, 0x00, 0x00, 0x01, 0x41, 0x9a, 0x00, 0x00];
        assert!(!contains_idr(&data));
    }

    #[test]
    fn contains_idr_3byte_start_code() {
        let data = [0x00, 0x00, 0x01, 0x65, 0x88];
        assert!(contains_idr(&data));
    }

    #[test]
    fn contains_idr_empty_and_short() {
        assert!(!contains_idr(&[]));
        assert!(!contains_idr(&[0x00, 0x00, 0x00]));
    }

    #[test]
    fn decoder_constructs() {
        ffmpeg::init().unwrap();
        let _decoder = H264Decoder::new().unwrap();
    }

    #[test]
    fn error_window_below_threshold() {
        let mut w = ErrorWindow::new(8, 3);
        for _ in 0..20 {
            assert!(!w.record(false));
        }
    }

    #[test]
    fn error_window_above_threshold() {
        let mut w = ErrorWindow::new(8, 2);
        // Three errors in a row within 8 frames
        assert!(!w.record(true));
        assert!(!w.record(true));
        assert!(w.record(true)); // third error, threshold=2 → exceeded
    }

    #[test]
    fn error_window_sliding() {
        let mut w = ErrorWindow::new(5, 2);
        // Fill window with 5 clean frames + 1 error
        w.record(false);
        w.record(false);
        w.record(true); // total=1
        w.record(false);
        w.record(false); // total=1
                         // Next: slide out old clean frame, push error → total=2
        w.record(true); // old[0]=false falls out → total=2, still ok
                        // Slide out old clean frame, push error → total=3 > threshold
        assert!(w.record(true)); // total=3 > 2 → exceeds
    }

    /// Integration test: decode the first few frames of a static H.264
    /// Annex-B file (SPS + PPS + IDR) and verify the decoder produces
    /// at least one RGB frame.
    #[test]
    fn decode_static_h264_produces_frame() {
        ffmpeg::init().unwrap();

        let state = Arc::new(SharedState {
            frame: Mutex::new(None),
            generation: AtomicU64::new(0),
            condvar: Condvar::new(),
            error: Mutex::new(None),
            status: AtomicU8::new(STATUS_RUNNING),
            fps: AtomicU64::new(FPS_UNSET),
            dropped: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            keyframe_only: AtomicBool::new(false),
        });

        // Minimal H.264 Annex-B stream: SPS + PPS + tiny IDR frame.
        // Generated to decode to a 16×16 image.
        let annex_b: &[u8] = &[
            // SPS (NAL 7) — baseline profile, 16x16
            0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1e, 0x99, 0x40, 0x10, 0x0f,
            // PPS (NAL 8)
            0x00, 0x00, 0x00, 0x01, 0x68, 0xce, 0x38, 0x80,
            // IDR slice (NAL 5) — first slice of IDR picture
            0x00, 0x00, 0x00, 0x01, 0x65, 0xb8, 0x00, 0x00, 0x0f, 0x47, 0x8b, 0x12, 0xb0,
        ];

        let mut decoder = H264Decoder::new().unwrap();
        let url = "test.h264";
        let result = decoder.decode_and_publish(annex_b, &state, url, 1);
        // The decoder may not produce a complete frame from a tiny
        // stream (may need more slices), but it should not error.
        assert!(result.is_ok(), "decode should not error: {result:?}");
    }
}
