//! Background workers that publish bus payloads over iceoryx2.
//!
//! Same pattern as [`crate::sink::AsyncOutputSink`]: a thread + bounded
//! channel.  Keeps the iceoryx2 `Publisher` (which is `!Sync`) local to
//! the worker, and gives the pipeline an `Arc<…Publisher>` it can share
//! between the streaming and pipelined modes.
//!
//! Detection messages go through [`DetectionPublisher`] (~5 KB, copied
//! by value).  Heavy raw-pixel payloads (`FrameMsg`, `CropBatchMsg`) go
//! through [`FramePublisher`] / [`CropPublisher`], which use the
//! [`Publisher::loan_uninit`] path so the multi-megabyte slot is never
//! materialised on the thread stack.

#![cfg(feature = "bus")]

use mana_bus::payload::{DetectionMsg, PulseSnapshotMsg};
use mana_bus::{Node, Topic};
use std::sync::mpsc::{SyncSender, TrySendError};
use std::thread::JoinHandle;
use tracing::{debug, warn};

#[cfg(feature = "bus-poses")]
use mana_bus::payload::PoseMsg;

#[cfg(feature = "bus-segments")]
use mana_bus::payload::SegmentMsg;

#[cfg(feature = "bus-frames")]
use crate::bus_bridge::FrameJob;
#[cfg(feature = "bus-frames")]
use mana_bus::payload::{FrameMsg, FRAME_MAX_BYTES};

#[cfg(feature = "bus-crops")]
use crate::bus_bridge::CropBatchJob;
#[cfg(feature = "bus-crops")]
use mana_bus::payload::{CropBatchMsg, CropMeta, CROP_BYTES, CROP_H, CROP_W, MAX_CROPS};
#[cfg(feature = "bus-crops")]
use std::ptr::addr_of_mut;

/// Async detection-publisher.  Drop joins the worker.
pub struct DetectionPublisher {
    tx: Option<SyncSender<DetectionMsg>>,
    handle: Option<JoinHandle<()>>,
}

impl DetectionPublisher {
    /// Spawn a publisher for `mana/detections/{node_id}`.
    pub fn start(node_id: String, capacity: usize) -> Result<Self, mana_bus::ManaBusError> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<DetectionMsg>(capacity.max(1));
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(), mana_bus::ManaBusError>>(1);

        let handle = std::thread::Builder::new()
            .name("mana-bus-detections".into())
            .spawn(move || {
                let node = match Node::current() {
                    Ok(n) => n,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let topic: Topic<DetectionMsg> = Topic::detections(&node_id);
                let publisher = match node.publisher(&topic) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));

                while let Ok(msg) = rx.recv() {
                    if let Err(e) = publisher.send(msg) {
                        warn!(error = %e, "detections publish failed");
                    }
                }
                debug!("detection publisher worker exiting");
            })
            .map_err(|e| {
                mana_bus::ManaBusError::PublisherCreate("mana-bus-detections".into(), e.to_string())
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                handle: Some(handle),
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(mana_bus::ManaBusError::PublisherCreate(
                "mana-bus-detections".into(),
                "worker died before signalling".into(),
            )),
        }
    }

    /// Best-effort submit.  Drops the message if the worker queue is
    /// full instead of blocking — detection publishing must not back-
    /// pressure the inference path.
    pub fn try_send(&self, msg: DetectionMsg) {
        if let Some(tx) = self.tx.as_ref() {
            match tx.try_send(msg) {
                Ok(_) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => {
                    warn!("detection publisher channel closed");
                }
            }
        }
    }
}

impl Drop for DetectionPublisher {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            drop(tx);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Async segment publisher. Drop joins the worker.
#[cfg(feature = "bus-segments")]
pub struct SegmentPublisher {
    tx: Option<SyncSender<SegmentMsg>>,
    handle: Option<JoinHandle<()>>,
}

#[cfg(feature = "bus-segments")]
impl SegmentPublisher {
    /// Spawn a publisher for `mana/segments/{node_id}`.
    pub fn start(node_id: String, capacity: usize) -> Result<Self, mana_bus::ManaBusError> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<SegmentMsg>(capacity.max(1));
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(), mana_bus::ManaBusError>>(1);
        let handle = std::thread::Builder::new()
            .name("mana-bus-segments".into())
            .spawn(move || {
                let node = match Node::current() {
                    Ok(node) => node,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let topic: Topic<SegmentMsg> = Topic::segments(&node_id);
                let publisher = match node.publisher(&topic) {
                    Ok(publisher) => publisher,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));
                while let Ok(msg) = rx.recv() {
                    if let Err(error) = publisher.send(msg) {
                        warn!(%error, "segments publish failed");
                    }
                }
                debug!("segment publisher worker exiting");
            })
            .map_err(|error| {
                mana_bus::ManaBusError::PublisherCreate(
                    "mana-bus-segments".into(),
                    error.to_string(),
                )
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                handle: Some(handle),
            }),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(mana_bus::ManaBusError::PublisherCreate(
                "mana-bus-segments".into(),
                "worker died before signalling".into(),
            )),
        }
    }

    /// Best-effort submit. Full queues drop messages without blocking inference.
    pub fn try_send(&self, msg: SegmentMsg) {
        if let Some(tx) = self.tx.as_ref() {
            match tx.try_send(msg) {
                Ok(()) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => warn!("segment publisher channel closed"),
            }
        }
    }
}

#[cfg(feature = "bus-segments")]
impl Drop for SegmentPublisher {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Async pose publisher. Drop joins the worker.
#[cfg(feature = "bus-poses")]
pub struct PosePublisher {
    tx: Option<SyncSender<PoseMsg>>,
    handle: Option<JoinHandle<()>>,
}

#[cfg(feature = "bus-poses")]
impl PosePublisher {
    /// Spawn a publisher for `mana/poses/{node_id}`.
    pub fn start(node_id: String, capacity: usize) -> Result<Self, mana_bus::ManaBusError> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<PoseMsg>(capacity.max(1));
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(), mana_bus::ManaBusError>>(1);
        let handle = std::thread::Builder::new()
            .name("mana-bus-poses".into())
            .spawn(move || {
                let node = match Node::current() {
                    Ok(node) => node,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let topic: Topic<PoseMsg> = Topic::poses(&node_id);
                let publisher = match node.publisher(&topic) {
                    Ok(publisher) => publisher,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));
                while let Ok(msg) = rx.recv() {
                    if let Err(error) = publisher.send(msg) {
                        warn!(%error, "poses publish failed");
                    }
                }
                debug!("pose publisher worker exiting");
            })
            .map_err(|error| {
                mana_bus::ManaBusError::PublisherCreate("mana-bus-poses".into(), error.to_string())
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                handle: Some(handle),
            }),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(mana_bus::ManaBusError::PublisherCreate(
                "mana-bus-poses".into(),
                "worker died before signalling".into(),
            )),
        }
    }

    /// Best-effort submit. Full queues drop messages without blocking inference.
    pub fn try_send(&self, msg: PoseMsg) {
        if let Some(tx) = self.tx.as_ref() {
            match tx.try_send(msg) {
                Ok(()) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => warn!("pose publisher channel closed"),
            }
        }
    }
}

#[cfg(feature = "bus-poses")]
impl Drop for PosePublisher {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

// Re-exports so the engine can reach pulse types via `bus`
#[allow(unused_imports)]
pub(crate) use mana_bus::payload as bus_payload;
#[allow(dead_code)]
type _PulseUse = PulseSnapshotMsg;

// ===========================================================================
// FramePublisher — `mana/frames/<node_id>`
// ===========================================================================

/// Async publisher for raw RGB8 frames.  Drop joins the worker.
#[cfg(feature = "bus-frames")]
pub struct FramePublisher {
    tx: Option<SyncSender<FrameJob>>,
    handle: Option<JoinHandle<()>>,
}

#[cfg(feature = "bus-frames")]
impl FramePublisher {
    /// Spawn a publisher for `mana/frames/{node_id}`.
    pub fn start(node_id: String, capacity: usize) -> Result<Self, mana_bus::ManaBusError> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<FrameJob>(capacity.max(1));
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(), mana_bus::ManaBusError>>(1);

        let handle = std::thread::Builder::new()
            .name("mana-bus-frames".into())
            .spawn(move || {
                let node = match Node::current() {
                    Ok(n) => n,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let topic: Topic<FrameMsg> = Topic::frames(&node_id);
                let publisher = match node.publisher(&topic) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));

                while let Ok(job) = rx.recv() {
                    if let Err(e) = publish_frame_job(&publisher, &job) {
                        warn!(error = %e, "frame publish failed");
                    }
                }
                debug!("frame publisher worker exiting");
            })
            .map_err(|e| {
                mana_bus::ManaBusError::PublisherCreate("mana-bus-frames".into(), e.to_string())
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                handle: Some(handle),
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(mana_bus::ManaBusError::PublisherCreate(
                "mana-bus-frames".into(),
                "worker died before signalling".into(),
            )),
        }
    }

    /// Best-effort submit.  Drops the job if the worker queue is full —
    /// publishing must not back-pressure the inference path.
    pub fn try_send(&self, job: FrameJob) {
        if let Some(tx) = self.tx.as_ref() {
            match tx.try_send(job) {
                Ok(_) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => {
                    warn!("frame publisher channel closed");
                }
            }
        }
    }
}

#[cfg(feature = "bus-frames")]
impl Drop for FramePublisher {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            drop(tx);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(feature = "bus-frames")]
fn publish_frame_job(
    publisher: &mana_bus::Publisher<FrameMsg>,
    job: &FrameJob,
) -> Result<(), mana_bus::ManaBusError> {
    let mut loan = publisher.loan_uninit()?;
    let n = job.bytes.len().min(FRAME_MAX_BYTES);
    let stride = job.w.saturating_mul(3);

    let sample = unsafe {
        let slot = loan.payload_mut().as_mut_ptr();
        std::ptr::addr_of_mut!((*slot).schema_version).write(FrameMsg::SCHEMA_VERSION);
        std::ptr::addr_of_mut!((*slot).frame_index).write(job.frame_index);
        std::ptr::addr_of_mut!((*slot).timestamp_ns).write(job.timestamp_ns);
        std::ptr::addr_of_mut!((*slot).w).write(job.w);
        std::ptr::addr_of_mut!((*slot).h).write(job.h);
        std::ptr::addr_of_mut!((*slot).stride).write(stride);
        std::ptr::addr_of_mut!((*slot).bytes_used).write(n as u32);
        std::ptr::addr_of_mut!((*slot).pixel_format).write(job.pixel_format);
        std::ptr::addr_of_mut!((*slot)._pad).write([0; 7]);

        let buf_ptr = std::ptr::addr_of_mut!((*slot).buf) as *mut u8;
        std::ptr::copy_nonoverlapping(job.bytes.as_ptr(), buf_ptr, n);
        if n < FRAME_MAX_BYTES {
            std::ptr::write_bytes(buf_ptr.add(n), 0, FRAME_MAX_BYTES - n);
        }
        loan.assume_init()
    };
    sample.send()
}

// ===========================================================================
// CropPublisher — `mana/crops/<node_id>`
// ===========================================================================

/// Async publisher for per-detection crop batches.  Drop joins the worker.
#[cfg(feature = "bus-crops")]
pub struct CropPublisher {
    tx: Option<SyncSender<CropBatchJob>>,
    handle: Option<JoinHandle<()>>,
}

#[cfg(feature = "bus-crops")]
impl CropPublisher {
    /// Spawn a publisher for `mana/crops/{node_id}`.
    pub fn start(node_id: String, capacity: usize) -> Result<Self, mana_bus::ManaBusError> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<CropBatchJob>(capacity.max(1));
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(), mana_bus::ManaBusError>>(1);

        let handle = std::thread::Builder::new()
            .name("mana-bus-crops".into())
            .spawn(move || {
                let node = match Node::current() {
                    Ok(n) => n,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let topic: Topic<CropBatchMsg> = Topic::crops(&node_id);
                let publisher = match node.publisher(&topic) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));

                while let Ok(job) = rx.recv() {
                    if let Err(e) = publish_crop_job(&publisher, &job) {
                        warn!(error = %e, "crop publish failed");
                    }
                }
                debug!("crop publisher worker exiting");
            })
            .map_err(|e| {
                mana_bus::ManaBusError::PublisherCreate("mana-bus-crops".into(), e.to_string())
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                handle: Some(handle),
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(mana_bus::ManaBusError::PublisherCreate(
                "mana-bus-crops".into(),
                "worker died before signalling".into(),
            )),
        }
    }

    /// Best-effort submit.
    pub fn try_send(&self, job: CropBatchJob) {
        if let Some(tx) = self.tx.as_ref() {
            match tx.try_send(job) {
                Ok(_) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => {
                    warn!("crop publisher channel closed");
                }
            }
        }
    }
}

#[cfg(feature = "bus-crops")]
impl Drop for CropPublisher {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            drop(tx);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(feature = "bus-crops")]
fn publish_crop_job(
    publisher: &mana_bus::Publisher<CropBatchMsg>,
    job: &CropBatchJob,
) -> Result<(), mana_bus::ManaBusError> {
    let mut loan = publisher.loan_uninit()?;
    let count = job.metas.len().min(MAX_CROPS);

    let sample = unsafe {
        let slot = loan.payload_mut().as_mut_ptr();
        addr_of_mut!((*slot).schema_version).write(CropBatchMsg::SCHEMA_VERSION);
        addr_of_mut!((*slot).frame_index).write(job.frame_index);
        addr_of_mut!((*slot).timestamp_ns).write(job.timestamp_ns);
        addr_of_mut!((*slot).frame_w).write(job.frame_w);
        addr_of_mut!((*slot).frame_h).write(job.frame_h);
        addr_of_mut!((*slot).count).write(count as u32);
        addr_of_mut!((*slot).crop_w).write(CROP_W);
        addr_of_mut!((*slot).crop_h).write(CROP_H);
        addr_of_mut!((*slot).pixel_format).write(0);
        addr_of_mut!((*slot)._pad).write([0; 7]);

        let metas_ptr = addr_of_mut!((*slot).metas) as *mut CropMeta;
        for i in 0..MAX_CROPS {
            let meta = if i < count {
                job.metas[i]
            } else {
                CropMeta::default()
            };
            metas_ptr.add(i).write(meta);
        }

        let data_ptr = addr_of_mut!((*slot).data) as *mut u8;
        let copy_len = (count * CROP_BYTES).min(job.bytes.len());
        std::ptr::copy_nonoverlapping(job.bytes.as_ptr(), data_ptr, copy_len);
        let total = MAX_CROPS * CROP_BYTES;
        if copy_len < total {
            std::ptr::write_bytes(data_ptr.add(copy_len), 0, total - copy_len);
        }

        loan.assume_init()
    };
    sample.send()
}
