//! Bus-side I/O: discovery + per-node subscribers + drain into AppState.
//!
//! Same single-threaded pattern as the supervisor and recorder.  Node
//! ids flow as interned `Arc<str>` ([`NodeId`]) so reconcile_discovery
//! is allocation-free on the steady-state path.

use std::collections::{BTreeSet, HashMap};
use std::time::{Duration, Instant};

use mana_bus::discovery::list_mana_services;
use mana_bus::payload::{CriticalEventMsg, DetectionMsg, PulseSnapshotMsg};
use mana_bus::{Node, Subscriber, Topic};

use crate::app::AppState;
use crate::domain::{Alarm, DetectionSummary, HealthSnapshot};
use crate::intern::{Interner, NodeId};

/// Reads the bus and feeds an [`AppState`].
pub struct BusWatcher {
    node: Node,
    intern: Interner,
    events_subs: HashMap<NodeId, Subscriber<CriticalEventMsg>>,
    detections_subs: HashMap<NodeId, Subscriber<DetectionMsg>>,
    pulse_subs: HashMap<NodeId, Subscriber<PulseSnapshotMsg>>,
    last_discovery: Instant,
    discovery_interval: Duration,
}

impl BusWatcher {
    /// Build a fresh watcher.  Opens the per-process iceoryx2 node.
    pub fn new(discovery_interval: Duration) -> Result<Self, anyhow::Error> {
        Ok(Self {
            node: Node::current()?,
            intern: Interner::default(),
            events_subs: HashMap::new(),
            detections_subs: HashMap::new(),
            pulse_subs: HashMap::new(),
            last_discovery: Instant::now()
                .checked_sub(Duration::from_secs(3600))
                .unwrap_or_else(Instant::now),
            discovery_interval,
        })
    }

    /// Drive one iteration — discovery (when due) + drain.
    pub fn tick(&mut self, state: &mut AppState) {
        let now = Instant::now();
        if now.duration_since(self.last_discovery) >= self.discovery_interval {
            let t0 = Instant::now();
            if let Err(e) = self.reconcile_discovery(state) {
                tracing::warn!(error = %e, "discovery");
            }
            state.stats.last_discovery_ms = t0.elapsed().as_millis() as u64;
            self.last_discovery = now;
        }
        self.drain_all(state);
    }

    fn reconcile_discovery(&mut self, state: &mut AppState) -> Result<(), anyhow::Error> {
        let services = list_mana_services(&["events", "detections", "pulse"])?;

        let mut events_alive: BTreeSet<NodeId> = BTreeSet::new();
        let mut det_alive: BTreeSet<NodeId> = BTreeSet::new();
        let mut pulse_alive: BTreeSet<NodeId> = BTreeSet::new();
        for s in &services {
            let id = self.intern.intern(&s.node_id);
            match s.kind.as_str() {
                "events" => {
                    events_alive.insert(id);
                }
                "detections" => {
                    det_alive.insert(id);
                }
                "pulse" => {
                    pulse_alive.insert(id);
                }
                _ => {}
            }
        }

        let mut all_alive: BTreeSet<NodeId> = BTreeSet::new();
        for n in events_alive
            .iter()
            .chain(det_alive.iter())
            .chain(pulse_alive.iter())
        {
            all_alive.insert(n.clone());
        }
        for node_id in &all_alive {
            let mut kinds: Vec<&str> = Vec::with_capacity(3);
            if events_alive.contains(node_id) {
                kinds.push("events");
            }
            if det_alive.contains(node_id) {
                kinds.push("detections");
            }
            if pulse_alive.contains(node_id) {
                kinds.push("pulse");
            }
            state.upsert_node(node_id.clone(), &kinds);
        }
        state.retain_nodes(&all_alive);
        state.rehydrate_selection();

        // Open subscribers for new nodes.
        for node_id in &events_alive {
            if self.events_subs.contains_key(node_id) {
                continue;
            }
            let topic: Topic<CriticalEventMsg> = Topic::events(node_id);
            if let Ok(sub) = self.node.subscriber(&topic) {
                self.events_subs.insert(node_id.clone(), sub);
            }
        }
        for node_id in &det_alive {
            if self.detections_subs.contains_key(node_id) {
                continue;
            }
            let topic: Topic<DetectionMsg> = Topic::detections(node_id);
            if let Ok(sub) = self.node.subscriber(&topic) {
                self.detections_subs.insert(node_id.clone(), sub);
            }
        }
        for node_id in &pulse_alive {
            if self.pulse_subs.contains_key(node_id) {
                continue;
            }
            let topic: Topic<PulseSnapshotMsg> = Topic::pulse(node_id);
            if let Ok(sub) = self.node.subscriber(&topic) {
                self.pulse_subs.insert(node_id.clone(), sub);
            }
        }

        // Drop subscribers for gone nodes.
        self.events_subs.retain(|k, _| events_alive.contains(k));
        self.detections_subs.retain(|k, _| det_alive.contains(k));
        self.pulse_subs.retain(|k, _| pulse_alive.contains(k));
        Ok(())
    }

    fn drain_all(&mut self, state: &mut AppState) {
        // Events → translate at the boundary → push into the ring.
        let ids: Vec<NodeId> = self.events_subs.keys().cloned().collect();
        for node_id in ids {
            let Some(sub) = self.events_subs.get(&node_id) else { continue };
            loop {
                match sub.try_receive() {
                    Ok(Some(s)) => {
                        let alarm = Alarm::from_wire(node_id.clone(), &s);
                        state.ring.push(alarm);
                    }
                    Ok(None) => break,
                    Err(e) => {
                        tracing::warn!(node_id = %node_id, error = %e, "events recv");
                        break;
                    }
                }
            }
        }

        // Detections → translate → ingest summary.
        let ids: Vec<NodeId> = self.detections_subs.keys().cloned().collect();
        for node_id in ids {
            let Some(sub) = self.detections_subs.get(&node_id) else { continue };
            loop {
                match sub.try_receive() {
                    Ok(Some(s)) => {
                        let summary = DetectionSummary::from_wire(&s);
                        if let Some(v) = state.nodes.get_mut(&node_id) {
                            v.ingest_detection(&summary);
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        tracing::warn!(node_id = %node_id, error = %e, "detections recv");
                        break;
                    }
                }
            }
        }

        // Pulse → translate freshest → ingest health snapshot.
        let ids: Vec<NodeId> = self.pulse_subs.keys().cloned().collect();
        for node_id in ids {
            let Some(sub) = self.pulse_subs.get(&node_id) else { continue };
            let mut latest = None;
            loop {
                match sub.try_receive() {
                    Ok(Some(s)) => latest = Some(s),
                    Ok(None) => break,
                    Err(e) => {
                        tracing::warn!(node_id = %node_id, error = %e, "pulse recv");
                        break;
                    }
                }
            }
            if let Some(s) = latest {
                let snap = HealthSnapshot::from_wire(&s);
                if let Some(v) = state.nodes.get_mut(&node_id) {
                    v.ingest_pulse(&snap);
                }
            }
        }
    }
}
