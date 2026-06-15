#![warn(missing_docs)]

//! `mana-supervisor` — health watchdog for mana-vision nodes.
//!
//! The supervisor subscribes to every discovered `mana/events/<node>` and
//! `mana/pulse/<node>` topic on the local host, evaluates per-node health
//! rules, and asks an [`Actuator`](actuator::Actuator) (usually
//! `systemctl`) to restart a unit when a node looks unhealthy.
//!
//! Topology is daemon-less: discovery and pub/sub are pure iceoryx2 SHM,
//! so a fresh supervisor can attach to a running fleet without any
//! prior registration.
//!
//! ```no_run
//! use mana_supervisor::{Supervisor, SupervisorConfig};
//! use mana_supervisor::actuator::DryRunActuator;
//!
//! # fn main() -> anyhow::Result<()> {
//! let cfg = SupervisorConfig::default();
//! let mut sup = Supervisor::new(cfg, Box::new(DryRunActuator::default()))?;
//! sup.run_forever()?;
//! # Ok(())
//! # }
//! ```

pub mod actuator;
pub mod config;
pub mod reporter;
pub mod rules;
pub mod state;
pub mod watcher;

pub use config::{NodeConfig, RestartPolicy, SupervisorConfig};
pub use state::{NodeState, RestartReason};
pub use watcher::Supervisor;
