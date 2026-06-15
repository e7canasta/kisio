//! Supervisor configuration — loaded from TOML.
//!
//! ```toml
//! [supervisor]
//! node_id = "supervisor"
//! discovery_interval_ms = 1000
//! drain_interval_ms = 100
//! pulse_stale_after_s = 10
//! min_restart_interval_s = 30
//! restart_on_fatal = true
//! restart_on_error_count = 5
//! restart_on_error_window_s = 60
//! restart_on_pulse_stale = true
//! default_unit_template = "mana-{node_id}.service"
//!
//! [nodes.cam_north]
//! unit = "mana-cam-north.service"
//! restart_policy = "on-fatal"
//!
//! [nodes.cam_south]
//! restart_policy = "any"
//! ```

use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

/// Top-level config — `[supervisor]` block + per-node overrides under
/// `[nodes.<id>]`.
#[derive(Debug, Clone, Deserialize)]
pub struct SupervisorConfig {
    /// Global parameters under `[supervisor]`.
    #[serde(default)]
    pub supervisor: SupervisorGlobal,
    /// Per-node overrides — keyed by `node_id`.
    #[serde(default)]
    pub nodes: HashMap<String, NodeConfig>,
}

/// Parameters that apply to the whole supervisor process.
#[derive(Debug, Clone, Deserialize)]
pub struct SupervisorGlobal {
    /// Node id under which the supervisor publishes its own events
    /// (`mana/events/<node_id>`).
    #[serde(default = "default_node_id")]
    pub node_id: String,

    /// How often to re-poll iceoryx2 service discovery for new nodes.
    #[serde(default = "default_discovery_interval_ms")]
    pub discovery_interval_ms: u64,

    /// How often the main loop drains subscribers between discovery polls.
    #[serde(default = "default_drain_interval_ms")]
    pub drain_interval_ms: u64,

    /// A node is considered stale if no pulse arrived in this many seconds.
    #[serde(default = "default_pulse_stale_after_s")]
    pub pulse_stale_after_s: u64,

    /// Minimum gap between two restarts of the same node.
    #[serde(default = "default_min_restart_interval_s")]
    pub min_restart_interval_s: u64,

    /// Restart immediately on the first Fatal event.
    #[serde(default = "default_true")]
    pub restart_on_fatal: bool,

    /// Restart when this many Error events arrive within
    /// [`Self::restart_on_error_window_s`].  Set to 0 to disable.
    #[serde(default = "default_restart_on_error_count")]
    pub restart_on_error_count: u32,

    /// Sliding window for the error-count rule.
    #[serde(default = "default_restart_on_error_window_s")]
    pub restart_on_error_window_s: u64,

    /// Restart when no pulse arrives within
    /// [`Self::pulse_stale_after_s`] (requires the node to have
    /// published at least one pulse first).
    #[serde(default = "default_true")]
    pub restart_on_pulse_stale: bool,

    /// Fallback unit name template — `{node_id}` is substituted.
    #[serde(default = "default_unit_template")]
    pub default_unit_template: String,
}

impl Default for SupervisorGlobal {
    fn default() -> Self {
        Self {
            node_id: default_node_id(),
            discovery_interval_ms: default_discovery_interval_ms(),
            drain_interval_ms: default_drain_interval_ms(),
            pulse_stale_after_s: default_pulse_stale_after_s(),
            min_restart_interval_s: default_min_restart_interval_s(),
            restart_on_fatal: true,
            restart_on_error_count: default_restart_on_error_count(),
            restart_on_error_window_s: default_restart_on_error_window_s(),
            restart_on_pulse_stale: true,
            default_unit_template: default_unit_template(),
        }
    }
}

/// Per-node overrides.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct NodeConfig {
    /// Override the unit name for this node.  When absent the
    /// [`SupervisorGlobal::default_unit_template`] is used.
    pub unit: Option<String>,
    /// Restart policy for this node.
    #[serde(default)]
    pub restart_policy: RestartPolicy,
}

/// What event categories trigger a restart for a given node.
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum RestartPolicy {
    /// Only Fatal events trigger a restart (default).
    #[default]
    OnFatal,
    /// Restart on pulse-stale only.
    OnPulseStale,
    /// Restart on any rule (Fatal, error-rate, pulse-stale).
    Any,
    /// Never automatically restart — log and publish events only.
    Manual,
}

impl Default for SupervisorConfig {
    fn default() -> Self {
        Self {
            supervisor: SupervisorGlobal::default(),
            nodes: HashMap::new(),
        }
    }
}

impl SupervisorConfig {
    /// Parse a config from a TOML file on disk.
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(&path).map_err(ConfigError::Io)?;
        Self::from_toml(&text)
    }

    /// Parse a config from a TOML string.
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        toml::from_str(text).map_err(ConfigError::Parse)
    }

    /// Resolve the systemd unit name for a given node id, using the
    /// per-node override or the global template.
    pub fn unit_for(&self, node_id: &str) -> String {
        if let Some(NodeConfig { unit: Some(u), .. }) = self.nodes.get(node_id) {
            return u.clone();
        }
        self.supervisor
            .default_unit_template
            .replace("{node_id}", node_id)
    }

    /// Resolve the restart policy for a node, defaulting to `OnFatal`.
    pub fn policy_for(&self, node_id: &str) -> RestartPolicy {
        self.nodes
            .get(node_id)
            .map(|n| n.restart_policy)
            .unwrap_or(RestartPolicy::OnFatal)
    }
}

/// Failure modes when loading a config.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// Failed to read the file.
    #[error("io: {0}")]
    Io(#[source] std::io::Error),
    /// Failed to parse the TOML body.
    #[error("parse: {0}")]
    Parse(#[source] toml::de::Error),
}

fn default_node_id() -> String {
    "supervisor".to_string()
}
fn default_discovery_interval_ms() -> u64 {
    1000
}
fn default_drain_interval_ms() -> u64 {
    100
}
fn default_pulse_stale_after_s() -> u64 {
    10
}
fn default_min_restart_interval_s() -> u64 {
    30
}
fn default_restart_on_error_count() -> u32 {
    5
}
fn default_restart_on_error_window_s() -> u64 {
    60
}
fn default_unit_template() -> String {
    "mana-{node_id}.service".to_string()
}
fn default_true() -> bool {
    true
}
