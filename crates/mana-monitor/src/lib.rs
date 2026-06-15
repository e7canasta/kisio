#![warn(missing_docs)]

//! `mana-monitor` — terminal-UI control panel for the mana-vision bus.
//!
//! Three live panels:
//!
//! - **Sidebar**: every `node_id` discovered on the local host, with
//!   the kinds (`E`/`D`/`P`) it publishes.
//! - **Detail**: counters, histograms and last detection count for the
//!   currently selected node.
//! - **Events**: streaming feed of `mana/events/*` across every
//!   discovered node, coloured by severity, capped to the last 1000.
//!
//! The crate ships as a single binary; the library half exposes
//! [`AppState`] and the event ring for unit tests.

pub mod app;
pub mod bus;
pub mod domain;
pub mod intern;
pub mod snapshot;
pub mod ui;

pub use app::{AppState, EventEntry, EventRing, LoopStats, NodeView, Selection};
pub use domain::{Alarm, DetectionSummary, HealthSnapshot, Severity};
pub use intern::NodeId;
pub use snapshot::{Snapshot, SnapshotExt};
