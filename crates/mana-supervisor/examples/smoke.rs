//! Smoke harness — run a dry-run supervisor against whatever is
//! currently published on the local iceoryx2 SHM.
//!
//! Combine with `cargo run -p mana-bus --example echo -- events-pub-level fatal cam_north "boom"`
//! to inject a Fatal event by hand and watch the supervisor react.
//!
//! ```sh
//! cargo run -p mana-supervisor --example smoke
//! ```

use mana_supervisor::actuator::DryRunActuator;
use mana_supervisor::{Supervisor, SupervisorConfig};

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init()
        .ok();

    let mut cfg = SupervisorConfig::default();
    cfg.supervisor.discovery_interval_ms = 500;
    cfg.supervisor.drain_interval_ms = 50;
    cfg.supervisor.min_restart_interval_s = 5;

    eprintln!("dry-run supervisor — discovering mana/events/* and mana/pulse/*");
    let mut sup = Supervisor::with_dry_run(cfg, Box::new(DryRunActuator::default()), true)?;
    sup.run_forever()
}
