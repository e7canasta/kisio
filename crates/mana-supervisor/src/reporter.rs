//! Publishes the supervisor's own events on `mana/events/<supervisor_node_id>`
//! so downstream consumers (HMI, recorder, other supervisors) can see
//! what restarts happened, when, and why.

use mana_bus::payload::{CriticalEventMsg, EventLevel};
use mana_bus::{ManaBusError, Node, Publisher, Topic};

use crate::state::RestartReason;

/// Thin wrapper that owns a publisher on `mana/events/<node_id>`.
pub struct Reporter {
    publisher: Publisher<CriticalEventMsg>,
    node_id: String,
}

impl Reporter {
    /// Open the events publisher.  Returns a fresh `Reporter` ready to
    /// emit on `mana/events/<node_id>`.
    pub fn new(node: &Node, node_id: &str) -> Result<Self, ManaBusError> {
        let topic: Topic<CriticalEventMsg> = Topic::events(node_id);
        let publisher = node.publisher(&topic)?;
        Ok(Self {
            publisher,
            node_id: node_id.to_string(),
        })
    }

    /// Publish a startup banner.
    pub fn report_startup(&self) -> Result<(), ManaBusError> {
        let msg = CriticalEventMsg::info(
            "supervisor",
            &format!("supervisor {} started", self.node_id),
        );
        self.publisher.send(msg)
    }

    /// Publish that the supervisor discovered a new node.
    pub fn report_discovered(&self, target: &str) -> Result<(), ManaBusError> {
        let msg = CriticalEventMsg::info("supervisor", &format!("discovered {target}"));
        self.publisher.send(msg)
    }

    /// Publish that a node disappeared from discovery.
    pub fn report_gone(&self, target: &str) -> Result<(), ManaBusError> {
        let msg = CriticalEventMsg::info("supervisor", &format!("gone {target}"));
        self.publisher.send(msg)
    }

    /// Publish a restart attempt — succeeded or failed.
    pub fn report_restart(
        &self,
        target: &str,
        unit: &str,
        reason: &RestartReason,
        dry_run: bool,
        outcome: Result<(), &str>,
    ) -> Result<(), ManaBusError> {
        let body = match (dry_run, &outcome) {
            (true, Ok(())) => format!(
                "dry-run restart {target}: unit={unit} category={}",
                reason.category()
            ),
            (false, Ok(())) => format!(
                "restarted {target}: unit={unit} category={}",
                reason.category()
            ),
            (_, Err(e)) => format!(
                "restart FAILED {target}: unit={unit} category={} err={e}",
                reason.category()
            ),
        };
        let level = if outcome.is_err() {
            EventLevel::Error
        } else {
            EventLevel::Warn
        };
        let msg = CriticalEventMsg::new(level, "supervisor", &body);
        self.publisher.send(msg)
    }

    /// Publish that the cooldown blocked a restart.
    pub fn report_cooldown(
        &self,
        target: &str,
        reason: &RestartReason,
    ) -> Result<(), ManaBusError> {
        let msg = CriticalEventMsg::new(
            EventLevel::Info,
            "supervisor",
            &format!("cooldown {target}: category={}", reason.category()),
        );
        self.publisher.send(msg)
    }
}
