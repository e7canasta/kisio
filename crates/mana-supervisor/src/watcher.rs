//! Main supervisor loop.
//!
//! Owns the iceoryx2 node, the actuator, the reporter, and a map of
//! [`WatchedNode`] entries keyed by `node_id`.  Each iteration:
//!
//! 1. If `discovery_interval_ms` has elapsed, re-poll
//!    [`mana_bus::discovery::list_mana_services`] and reconcile the
//!    watched-set (open subscribers for new nodes, drop watchers for
//!    nodes no longer published).
//! 2. Drain pending events and pulses on each watched subscriber.
//! 3. Emit a `Tick` observation to catch pulse-stale conditions.
//!
//! The loop is single-threaded by design: subscribers are checked
//! round-robin, no threads — same pattern as the `discover` example.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use mana_bus::discovery::list_mana_services;
use mana_bus::payload::{CriticalEventMsg, PulseSnapshotMsg};
use mana_bus::{Node, Subscriber, Topic};

use crate::actuator::Actuator;
use crate::config::SupervisorConfig;
use crate::reporter::Reporter;
use crate::rules::{evaluate, Observation};
use crate::state::{NodeState, RestartReason};

/// One watched node — its subscribers + state.
struct WatchedNode {
    events_sub: Subscriber<CriticalEventMsg>,
    pulse_sub: Option<Subscriber<PulseSnapshotMsg>>,
    state: NodeState,
}

/// The supervisor.  Construct with [`Supervisor::new`], then call
/// [`Supervisor::run_forever`] (or [`Supervisor::tick`] for a single
/// iteration in tests).
pub struct Supervisor {
    node: Node,
    config: SupervisorConfig,
    actuator: Box<dyn Actuator>,
    reporter: Reporter,
    dry_run: bool,
    watched: HashMap<String, WatchedNode>,
    last_discovery: Instant,
}

impl Supervisor {
    /// Build a new supervisor.  `actuator` decides what "restart" means
    /// — see [`crate::actuator::SystemdActuator`] / [`crate::actuator::DryRunActuator`].
    pub fn new(
        config: SupervisorConfig,
        actuator: Box<dyn Actuator>,
    ) -> Result<Self, anyhow::Error> {
        Self::with_dry_run(config, actuator, false)
    }

    /// Like [`Self::new`] but flags this supervisor as dry-run for the
    /// purposes of event reporting.  Use together with
    /// [`crate::actuator::DryRunActuator`] for a fully no-op pipeline.
    pub fn with_dry_run(
        config: SupervisorConfig,
        actuator: Box<dyn Actuator>,
        dry_run: bool,
    ) -> Result<Self, anyhow::Error> {
        let node = Node::current()?;
        let reporter = Reporter::new(&node, &config.supervisor.node_id)?;
        reporter.report_startup()?;
        Ok(Self {
            node,
            config,
            actuator,
            reporter,
            dry_run,
            watched: HashMap::new(),
            last_discovery: Instant::now()
                .checked_sub(Duration::from_secs(3600))
                .unwrap_or_else(Instant::now),
        })
    }

    /// How many nodes are currently watched.
    pub fn watched_count(&self) -> usize {
        self.watched.len()
    }

    /// Run forever, blocking the calling thread.
    pub fn run_forever(&mut self) -> Result<(), anyhow::Error> {
        loop {
            self.tick()?;
            std::thread::sleep(Duration::from_millis(
                self.config.supervisor.drain_interval_ms,
            ));
        }
    }

    /// One iteration of the main loop — useful for tests.
    pub fn tick(&mut self) -> Result<(), anyhow::Error> {
        let now = Instant::now();

        if now.duration_since(self.last_discovery)
            >= Duration::from_millis(self.config.supervisor.discovery_interval_ms)
        {
            self.reconcile_discovery(now)?;
            self.last_discovery = now;
        }

        self.drain_all(now);
        self.tick_pulse_stale(now);
        Ok(())
    }

    /// Re-poll discovery, open subscribers for new nodes, drop ones gone.
    fn reconcile_discovery(&mut self, now: Instant) -> Result<(), anyhow::Error> {
        let services = list_mana_services(&["events", "pulse"])?;

        // Group by node_id → set of kinds present.
        let mut by_node: HashMap<String, HashSet<String>> = HashMap::new();
        for s in &services {
            // Skip the supervisor's own events topic — we'd just echo
            // our own reports.
            if s.kind == "events" && s.node_id == self.config.supervisor.node_id {
                continue;
            }
            by_node
                .entry(s.node_id.clone())
                .or_default()
                .insert(s.kind.clone());
        }

        // Add or upgrade watchers for currently discovered nodes.
        for (node_id, kinds) in &by_node {
            let needs_events = kinds.contains("events");
            let needs_pulse = kinds.contains("pulse");
            if !needs_events {
                // We only watch nodes that publish events — a pulse-only
                // node is unusual enough to skip for now.
                continue;
            }
            if let Some(w) = self.watched.get_mut(node_id) {
                w.state.last_seen = now;
                if needs_pulse && w.pulse_sub.is_none() {
                    let topic: Topic<PulseSnapshotMsg> = Topic::pulse(node_id);
                    match self.node.subscriber(&topic) {
                        Ok(sub) => w.pulse_sub = Some(sub),
                        Err(e) => tracing::warn!(node_id, error = %e, "subscribe pulse"),
                    }
                }
            } else {
                let events_topic: Topic<CriticalEventMsg> = Topic::events(node_id);
                let events_sub = match self.node.subscriber(&events_topic) {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::warn!(node_id, error = %e, "subscribe events");
                        continue;
                    }
                };
                let pulse_sub = if needs_pulse {
                    let topic: Topic<PulseSnapshotMsg> = Topic::pulse(node_id);
                    self.node.subscriber(&topic).ok()
                } else {
                    None
                };
                let _ = self.reporter.report_discovered(node_id);
                tracing::info!(node_id, has_pulse = pulse_sub.is_some(), "watching");
                self.watched.insert(
                    node_id.clone(),
                    WatchedNode {
                        events_sub,
                        pulse_sub,
                        state: NodeState::new(now),
                    },
                );
            }
        }

        // Drop watchers for nodes no longer discovered.
        let alive: HashSet<&String> = by_node.keys().collect();
        let gone: Vec<String> = self
            .watched
            .keys()
            .filter(|k| !alive.contains(k))
            .cloned()
            .collect();
        for g in gone {
            tracing::info!(node_id = %g, "no longer discovered, dropping watcher");
            let _ = self.reporter.report_gone(&g);
            self.watched.remove(&g);
        }

        Ok(())
    }

    fn drain_all(&mut self, now: Instant) {
        // Collect node ids first to satisfy the borrow checker — we
        // need &mut self.reporter / &self.config inside the loop.
        let ids: Vec<String> = self.watched.keys().cloned().collect();
        for node_id in ids {
            self.drain_one(&node_id, now);
        }
    }

    fn drain_one(&mut self, node_id: &str, now: Instant) {
        // Pull every queued event.
        let mut events: Vec<(u8, String, String)> = Vec::new();
        if let Some(w) = self.watched.get_mut(node_id) {
            loop {
                match w.events_sub.try_receive() {
                    Ok(Some(sample)) => {
                        events.push((
                            sample.level,
                            sample.source_str().to_string(),
                            sample.message_str().to_string(),
                        ));
                    }
                    Ok(None) => break,
                    Err(e) => {
                        tracing::warn!(node_id, error = %e, "events recv");
                        break;
                    }
                }
            }
            // Pull every queued pulse.
            if let Some(pulse_sub) = w.pulse_sub.as_ref() {
                loop {
                    match pulse_sub.try_receive() {
                        Ok(Some(_)) => {
                            w.state.record_pulse(now);
                        }
                        Ok(None) => break,
                        Err(e) => {
                            tracing::warn!(node_id, error = %e, "pulse recv");
                            break;
                        }
                    }
                }
            }
        }

        // Process events through the rule engine.
        for (level, source, message) in events {
            // For Error-level events, record before evaluating so the
            // rule engine sees the up-to-date count.
            if level == 2 {
                if let Some(w) = self.watched.get_mut(node_id) {
                    w.state
                        .record_error(now, self.config.supervisor.restart_on_error_window_s);
                }
            }
            let obs = Observation::Event {
                level,
                source,
                message,
            };
            self.evaluate_and_act(node_id, &obs, now);
        }
    }

    fn tick_pulse_stale(&mut self, now: Instant) {
        let ids: Vec<String> = self.watched.keys().cloned().collect();
        for node_id in ids {
            self.evaluate_and_act(&node_id, &Observation::Tick, now);
        }
    }

    fn evaluate_and_act(&mut self, node_id: &str, obs: &Observation, now: Instant) {
        let policy = self.config.policy_for(node_id);
        let reason = {
            let Some(w) = self.watched.get(node_id) else {
                return;
            };
            evaluate(policy, &w.state, &self.config.supervisor, obs, now)
        };
        let Some(reason) = reason else { return };

        // Cooldown gate.
        let on_cooldown = {
            let Some(w) = self.watched.get(node_id) else {
                return;
            };
            !w.state
                .cooldown_elapsed(now, self.config.supervisor.min_restart_interval_s)
        };
        if on_cooldown {
            let _ = self.reporter.report_cooldown(node_id, &reason);
            tracing::info!(
                node_id,
                category = reason.category(),
                "cooldown — skipping restart"
            );
            return;
        }

        self.act(node_id, reason, now);
    }

    fn act(&mut self, node_id: &str, reason: RestartReason, now: Instant) {
        let unit = self.config.unit_for(node_id);
        tracing::warn!(
            node_id,
            unit = %unit,
            category = reason.category(),
            dry_run = self.dry_run,
            "restarting"
        );
        let outcome = self.actuator.restart(&unit).map_err(|e| e.to_string());
        let outcome_for_report = match &outcome {
            Ok(()) => Ok(()),
            Err(s) => Err(s.as_str()),
        };
        let _ =
            self.reporter
                .report_restart(node_id, &unit, &reason, self.dry_run, outcome_for_report);
        if outcome.is_ok() {
            if let Some(w) = self.watched.get_mut(node_id) {
                w.state.mark_restarted(now);
            }
        }
    }
}
