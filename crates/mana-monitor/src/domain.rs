//! Domain types — the operator's vocabulary, decoupled from the wire.
//!
//! The wire layer (`mana_bus::payload::*`) speaks bytes, ports, levels
//! as `u8`, fixed-size arrays.  The operator speaks `Severity::Fatal`,
//! `Alarm`, `HealthSnapshot`.  This module is the anti-corruption layer
//! that translates between the two; the rest of the monitor crate only
//! ever sees domain types.
//!
//! Translation lives in [`Severity::from_wire`], [`Alarm::from_wire`],
//! [`DetectionSummary::from_wire`], [`HealthSnapshot::from_wire`].

use crate::intern::NodeId;
use mana_bus::payload::{CriticalEventMsg, DetectionMsg, PulseSnapshotMsg};

/// Operator-facing severity ladder.  Mirrors `mana_bus::payload::EventLevel`
/// but is owned by *this* context so the monitor can evolve the
/// semantics without breaking against bus schema bumps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    /// Informational heartbeat — nothing the operator needs to act on.
    Info,
    /// Something looked odd; worth eyeballing.
    Warn,
    /// A stage failed; data may have been lost.
    Error,
    /// Process is dying / restarting; immediate attention.
    Fatal,
}

impl Severity {
    /// Translate from the wire `level: u8` field.  Unknown levels fall
    /// back to `Info` — defensible default, matches the bus convention.
    pub fn from_wire(level: u8) -> Self {
        match level {
            1 => Severity::Warn,
            2 => Severity::Error,
            3 => Severity::Fatal,
            _ => Severity::Info,
        }
    }

    /// Short label for status bars and lists.
    pub fn label(self) -> &'static str {
        match self {
            Severity::Info => " INFO",
            Severity::Warn => " WARN",
            Severity::Error => "ERROR",
            Severity::Fatal => "FATAL",
        }
    }
}

/// One alarm — the operator-level event that gets surfaced in the feed.
///
/// What the wire calls a `CriticalEventMsg` we call an `Alarm`: same
/// data, but in a shape that doesn't change when `mana-bus` decides to
/// reorder fields or add a `cause` enum.
#[derive(Debug, Clone)]
pub struct Alarm {
    /// Originating node.
    pub node: NodeId,
    /// Operator severity.
    pub severity: Severity,
    /// Source subsystem (`"inference"`, `"decode"`, …).
    pub source: String,
    /// Free-form message body.
    pub message: String,
    /// Unix-nanosecond timestamp from the payload.
    pub ts_ns: u64,
}

impl Alarm {
    /// Translate from the wire payload.  `node` is already interned;
    /// strings are copied because the wire arrays are `[u8; N]` and
    /// not borrow-able once the sample is dropped.
    pub fn from_wire(node: NodeId, msg: &CriticalEventMsg) -> Self {
        Self {
            node,
            severity: Severity::from_wire(msg.level),
            source: msg.source_str().to_string(),
            message: msg.message_str().to_string(),
            ts_ns: msg.timestamp_ns,
        }
    }
}

/// Operator-level summary of one detection frame — drops the bbox
/// payload (the monitor doesn't draw boxes) and keeps only the count
/// + timestamp the sidebar needs.
#[derive(Debug, Clone, Copy)]
pub struct DetectionSummary {
    /// Pipeline frame index.
    pub frame_index: u32,
    /// Number of detections.
    pub count: u32,
    /// Unix-nanosecond timestamp.
    pub ts_ns: u64,
}

impl DetectionSummary {
    /// Translate from the wire payload.
    pub fn from_wire(msg: &DetectionMsg) -> Self {
        Self {
            frame_index: msg.frame_index,
            count: msg.count,
            ts_ns: msg.timestamp_ns,
        }
    }
}

/// Operator-level snapshot of one node's health.
///
/// The wire's `PulseSnapshotMsg` carries 32 fixed slots of histograms +
/// 32 of counters + 64 of events, all inline arrays.  The operator
/// view is a `Vec` of *only* the populated entries, in strings the UI
/// can render directly.
#[derive(Debug, Clone, Default)]
pub struct HealthSnapshot {
    /// Capture timestamp in unix-ns.
    pub ts_ns: u64,
    /// Process uptime in milliseconds.
    pub uptime_ms: u64,
    /// `(name, total)` counters.
    pub counters: Vec<(String, f64)>,
    /// `(name, mean, p95)` histograms.
    pub histograms: Vec<(String, f32, f32)>,
}

impl HealthSnapshot {
    /// Translate from the wire payload.
    pub fn from_wire(msg: &PulseSnapshotMsg) -> Self {
        Self {
            ts_ns: msg.captured_at_ns,
            uptime_ms: msg.uptime_ms,
            counters: msg
                .counters()
                .iter()
                .map(|c| (c.name_str().to_string(), c.total as f64))
                .collect(),
            histograms: msg
                .histograms()
                .iter()
                .map(|h| (h.name_str().to_string(), h.mean, h.p95))
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn severity_maps_all_levels() {
        assert_eq!(Severity::from_wire(0), Severity::Info);
        assert_eq!(Severity::from_wire(1), Severity::Warn);
        assert_eq!(Severity::from_wire(2), Severity::Error);
        assert_eq!(Severity::from_wire(3), Severity::Fatal);
        // Unknown ⇒ Info, not panic.
        assert_eq!(Severity::from_wire(255), Severity::Info);
    }

    #[test]
    fn alarm_from_wire_copies_strings() {
        let mut intern = crate::intern::Interner::default();
        let n = intern.intern("cam_north");
        let msg = CriticalEventMsg::error("inference", "OOM");
        let a = Alarm::from_wire(n.clone(), &msg);
        assert_eq!(a.severity, Severity::Error);
        assert_eq!(a.source, "inference");
        assert_eq!(a.message, "OOM");
        assert_eq!(a.node, n);
    }
}
