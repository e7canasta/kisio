//! Application state — what the UI renders and the input loop mutates.
//!
//! Composed of three cohesive sub-structs:
//! - [`Selection`] — pinned cursor on the node sidebar.
//! - [`EventRing`] — capped feed of recent events with a pause toggle.
//! - [`LoopStats`] — runtime metrics displayed in the status bar.
//!
//! Node ids flow as [`crate::intern::NodeId`] (`Arc<str>`) — see
//! [`crate::intern`] for the why.

use crate::domain::{Alarm, DetectionSummary, HealthSnapshot, Severity};
use crate::intern::NodeId;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// `EventEntry` was the original name of what the operator calls an
/// [`Alarm`].  The alias is kept for downstream code (tests, README) —
/// new code should use [`Alarm`] directly.
pub type EventEntry = Alarm;

/// Snapshot of one watched node — what the sidebar + detail panel reads.
#[derive(Debug, Clone, Default)]
pub struct NodeView {
    /// Set of kinds present at discovery: `events`/`detections`/`pulse`.
    pub kinds: Vec<String>,
    /// Last detection count (from `mana/detections/<node>`).
    pub last_det_count: Option<u32>,
    /// Total detection messages seen since startup.
    pub det_msgs: u64,
    /// Captured-at timestamp of the most recent pulse, if any.
    pub last_pulse_ts: Option<u64>,
    /// Compact list of `(name, value)` counters from the last pulse.
    pub counters: Vec<(String, f64)>,
    /// Compact list of `(name, mean, p95)` histograms from the last pulse.
    pub histograms: Vec<(String, f32, f32)>,
}

impl NodeView {
    /// Fold a [`DetectionSummary`] into the view — bumps the message
    /// counter and refreshes the last bbox count.  Takes a domain type,
    /// not the wire payload: the translation lives at the bus boundary.
    pub fn ingest_detection(&mut self, summary: &DetectionSummary) {
        self.last_det_count = Some(summary.count);
        self.det_msgs += 1;
    }

    /// Fold a [`HealthSnapshot`] into the view — replaces the cached
    /// counters/histograms.  Pulse is a snapshot type so per-sample
    /// state is meaningless; we keep the freshest one only.
    pub fn ingest_pulse(&mut self, snap: &HealthSnapshot) {
        self.last_pulse_ts = Some(snap.ts_ns);
        self.counters = snap.counters.clone();
        self.histograms = snap.histograms.clone();
    }
}

/// Pinned cursor over the node sidebar.
#[derive(Debug, Clone, Default)]
pub struct Selection {
    /// Index into the sorted node map.  Derived from `pinned_id`.
    pub idx: usize,
    /// `node_id` the operator picked.  When the node disappears, the
    /// next `rehydrate` snaps back to the first available one.
    pub pinned_id: Option<NodeId>,
}

impl Selection {
    /// Move the cursor by `delta` within `[0, n-1]` and pin the new id.
    pub fn move_by(&mut self, delta: i32, ordered_ids: &[NodeId]) {
        if ordered_ids.is_empty() {
            self.idx = 0;
            self.pinned_id = None;
            return;
        }
        let n = ordered_ids.len() as i32;
        let next = ((self.idx as i32) + delta).clamp(0, n - 1) as usize;
        self.idx = next;
        self.pinned_id = Some(ordered_ids[next].clone());
    }

    /// Re-derive `idx` from `pinned_id` after the node set changed.
    pub fn rehydrate(&mut self, ordered_ids: &[NodeId]) {
        if ordered_ids.is_empty() {
            self.idx = 0;
            self.pinned_id = None;
            return;
        }
        match &self.pinned_id {
            Some(id) => match ordered_ids.iter().position(|k| k == id) {
                Some(idx) => self.idx = idx,
                None => {
                    self.idx = 0;
                    self.pinned_id = Some(ordered_ids[0].clone());
                }
            },
            None => {
                self.idx = 0;
                self.pinned_id = Some(ordered_ids[0].clone());
            }
        }
    }

    /// Snap to the first node.
    pub fn first(&mut self, ordered_ids: &[NodeId]) {
        if let Some(id) = ordered_ids.first() {
            self.idx = 0;
            self.pinned_id = Some(id.clone());
        }
    }

    /// Snap to the last node.
    pub fn last(&mut self, ordered_ids: &[NodeId]) {
        if let Some(id) = ordered_ids.last() {
            self.idx = ordered_ids.len() - 1;
            self.pinned_id = Some(id.clone());
        }
    }
}

/// Capped ring of alarms, with a pause toggle.
#[derive(Debug, Clone)]
pub struct EventRing {
    /// Most recent alarms first-out (front is oldest).
    pub items: VecDeque<Alarm>,
    /// Hard cap on `items.len()`.
    pub cap: usize,
    /// When true, [`push`] swallows the call without growing.
    pub paused: bool,
}

impl Default for EventRing {
    fn default() -> Self {
        Self {
            items: VecDeque::new(),
            cap: 1000,
            paused: false,
        }
    }
}

impl EventRing {
    /// Append, dropping oldest when over `cap`.  Returns `false` if
    /// `paused` swallowed the call.
    pub fn push(&mut self, a: Alarm) -> bool {
        if self.paused {
            return false;
        }
        if self.items.len() == self.cap {
            self.items.pop_front();
        }
        self.items.push_back(a);
        true
    }

    /// Count alarms by severity: returns `(warn, err, fatal)`.
    pub fn counts_by_severity(&self) -> (u32, u32, u32) {
        let mut w = 0;
        let mut e = 0;
        let mut f = 0;
        for it in &self.items {
            match it.severity {
                Severity::Warn => w += 1,
                Severity::Error => e += 1,
                Severity::Fatal => f += 1,
                Severity::Info => {}
            }
        }
        (w, e, f)
    }
}

/// Runtime metrics displayed in the status bar.
#[derive(Debug, Clone, Default)]
pub struct LoopStats {
    /// Wall-clock seconds since process start, refreshed on tick.
    pub uptime_s: u64,
    /// Latest discovery poll latency in milliseconds.
    pub last_discovery_ms: u64,
}

/// Top-level application state — composed of focused sub-structs.
#[derive(Debug, Clone, Default)]
pub struct AppState {
    /// All currently known nodes, sorted by `node_id`.
    pub nodes: BTreeMap<NodeId, NodeView>,
    /// Pinned cursor on the node sidebar.
    pub selection: Selection,
    /// Capped event feed.
    pub ring: EventRing,
    /// Runtime metrics.
    pub stats: LoopStats,
}

impl AppState {
    /// Convenience for tests / key handlers.
    pub fn move_selection(&mut self, delta: i32) {
        let ids: Vec<NodeId> = self.nodes.keys().cloned().collect();
        self.selection.move_by(delta, &ids);
    }

    /// Re-derive the cursor index from the pinned id.  Call after any
    /// mutation that may have changed the node set.
    pub fn rehydrate_selection(&mut self) {
        let ids: Vec<NodeId> = self.nodes.keys().cloned().collect();
        self.selection.rehydrate(&ids);
    }

    /// Currently selected `(node_id, NodeView)`, if any.
    pub fn selected_node(&self) -> Option<(&NodeId, &NodeView)> {
        self.nodes.iter().nth(self.selection.idx)
    }

    /// Insert a new node or upgrade its kind set in-place.  Returns
    /// `true` if this call introduced a previously unknown node.
    pub fn upsert_node(&mut self, node_id: NodeId, kinds: &[&str]) -> bool {
        match self.nodes.get_mut(&node_id) {
            Some(v) => {
                for k in kinds {
                    if !v.kinds.iter().any(|s| s == *k) {
                        v.kinds.push((*k).to_string());
                    }
                }
                v.kinds.sort();
                false
            }
            None => {
                let v = NodeView {
                    kinds: kinds.iter().map(|k| (*k).to_string()).collect(),
                    ..NodeView::default()
                };
                self.nodes.insert(node_id, v);
                true
            }
        }
    }

    /// Drop nodes that no longer appear on the bus.
    pub fn retain_nodes(&mut self, alive: &BTreeSet<NodeId>) {
        self.nodes.retain(|k, _| alive.contains(k));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intern::Interner;

    fn ev(node: NodeId, level: u8, ts: u64) -> EventEntry {
        Alarm {
            node,
            severity: Severity::from_wire(level),
            source: "src".into(),
            message: format!("m{ts}"),
            ts_ns: ts,
        }
    }

    #[test]
    fn ring_caps_at_cap() {
        let mut intern = Interner::default();
        let n = intern.intern("n");
        let mut r = EventRing::default();
        r.cap = 3;
        for i in 0..5u64 {
            r.push(ev(n.clone(), 0, i));
        }
        assert_eq!(r.items.len(), 3);
        assert_eq!(r.items.front().unwrap().ts_ns, 2);
        assert_eq!(r.items.back().unwrap().ts_ns, 4);
    }

    #[test]
    fn paused_swallows_push() {
        let mut intern = Interner::default();
        let n = intern.intern("n");
        let mut r = EventRing::default();
        r.paused = true;
        assert!(!r.push(ev(n, 0, 0)));
        assert!(r.items.is_empty());
    }

    #[test]
    fn ring_counts_by_severity() {
        let mut intern = Interner::default();
        let n = intern.intern("n");
        let mut r = EventRing::default();
        for lvl in [0u8, 1, 2, 2, 3] {
            r.push(ev(n.clone(), lvl, 0));
        }
        assert_eq!(r.counts_by_severity(), (1, 2, 1));
    }

    #[test]
    fn selection_clamps_to_range() {
        let mut s = AppState::default();
        let mut intern = Interner::default();
        s.upsert_node(intern.intern("a"), &["events"]);
        s.upsert_node(intern.intern("b"), &["pulse"]);
        s.upsert_node(intern.intern("c"), &["events", "pulse"]);
        s.move_selection(10);
        assert_eq!(s.selection.idx, 2);
        s.move_selection(-100);
        assert_eq!(s.selection.idx, 0);
    }

    #[test]
    fn upsert_returns_true_only_for_new_nodes() {
        let mut s = AppState::default();
        let mut intern = Interner::default();
        let a = intern.intern("a");
        assert!(s.upsert_node(a.clone(), &["events"]));
        assert!(!s.upsert_node(a.clone(), &["pulse"]));
        let v = s.nodes.get(&a).unwrap();
        assert_eq!(v.kinds, vec!["events".to_string(), "pulse".to_string()]);
    }

    #[test]
    fn rehydrate_keeps_cursor_on_pinned_id_after_new_node() {
        let mut s = AppState::default();
        let mut intern = Interner::default();
        s.upsert_node(intern.intern("cam_north"), &["events"]);
        s.upsert_node(intern.intern("cam_south"), &["events"]);
        s.move_selection(1); // cam_south
        assert_eq!(
            s.selection.pinned_id.as_deref(),
            Some("cam_south")
        );

        s.upsert_node(intern.intern("cam_alpha"), &["events"]);
        s.rehydrate_selection();
        let (id, _) = s.selected_node().unwrap();
        assert_eq!(id.as_ref(), "cam_south");
        assert_eq!(s.selection.idx, 2);
    }

    #[test]
    fn ingest_detection_updates_counters() {
        let mut v = NodeView::default();
        let summary = DetectionSummary {
            frame_index: 7,
            count: 1,
            ts_ns: 0,
        };
        v.ingest_detection(&summary);
        assert_eq!(v.last_det_count, Some(1));
        assert_eq!(v.det_msgs, 1);
        v.ingest_detection(&summary);
        assert_eq!(v.det_msgs, 2);
    }

    #[test]
    fn ingest_pulse_replaces_counters_and_histograms() {
        let mut v = NodeView::default();
        let snap = HealthSnapshot {
            ts_ns: 12345,
            uptime_ms: 9000,
            counters: vec![("frames_in".to_string(), 1234.0)],
            histograms: vec![("inference_ms".to_string(), 18.4, 27.1)],
        };
        v.ingest_pulse(&snap);
        assert_eq!(v.last_pulse_ts, Some(12345));
        assert_eq!(v.counters.len(), 1);
        assert_eq!(v.counters[0].0, "frames_in");
        assert_eq!(v.histograms.len(), 1);
        assert_eq!(v.histograms[0].0, "inference_ms");
        assert!((v.histograms[0].1 - 18.4).abs() < 1e-3);
    }

    #[test]
    fn rehydrate_falls_back_when_pinned_id_vanishes() {
        let mut s = AppState::default();
        let mut intern = Interner::default();
        let a = intern.intern("a");
        let b = intern.intern("b");
        s.upsert_node(a.clone(), &["events"]);
        s.upsert_node(b.clone(), &["events"]);
        s.move_selection(1); // "b"

        let mut alive = BTreeSet::new();
        alive.insert(a.clone());
        s.retain_nodes(&alive);
        s.rehydrate_selection();
        let (id, _) = s.selected_node().unwrap();
        assert_eq!(id.as_ref(), "a");
        assert_eq!(s.selection.pinned_id.as_deref(), Some("a"));
    }
}
