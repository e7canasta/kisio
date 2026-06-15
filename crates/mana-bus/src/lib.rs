#![warn(missing_docs)]

//! `mana-bus` — typed pub/sub message bus for mana-vision processes.
//!
//! Built on top of [iceoryx2] — pure-Rust, daemon-less, zero-copy shared
//! memory.  Each topic is a strongly-typed channel between processes on
//! the same host; payloads must be `Copy + 'static + repr(C)` because
//! they live in shared memory pre-allocated by iceoryx2.
//!
//! # Topic naming
//!
//! ```text
//! mana/<kind>/<node_id>
//!     pulse        — rolling-window metrics + events (mana-pulse)
//!     events       — critical system events
//!     detections   — post-NMS inference output
//!     poses        — pose detections with 17 COCO keypoints
//!     segments     — segmentation polygons
//!     frames       — raw decode frame (HEAVY, opt-in via `frames` feature)
//!     crops        — centred crop / ROI
//!     control      — control-plane commands to a node
//! ```
//!
//! `node_id` resolves in this order: `MANA_NODE_ID` env, the value passed
//! to [`Node::with_id`], or `{hostname}-{pid}` as fallback.
//!
//! # Example
//!
//! ```no_run
//! use mana_bus::{Node, Topic};
//! use mana_bus::payload::CriticalEventMsg;
//!
//! # fn main() -> Result<(), mana_bus::ManaBusError> {
//! let node = Node::current()?;
//! let topic: Topic<CriticalEventMsg> = Topic::events("cam_north");
//!
//! let publisher = node.publisher(&topic)?;
//! let mut slot = publisher.loan()?;
//! slot.write(CriticalEventMsg::error("startup", "VA-API not available"));
//! slot.send()?;
//! # Ok(())
//! # }
//! ```

mod error;
mod node;
mod publisher;
mod subscriber;
mod topic;

pub mod discovery;
pub mod payload;

pub use error::ManaBusError;
pub use node::{node_id_default, Node};
pub use publisher::{Loan, LoanUninit, Publisher};
pub use subscriber::{Sample, Subscriber};
pub use topic::{Kind, Topic};
