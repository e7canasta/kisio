//! mana-supervisor CLI — watch mana/events/* + mana/pulse/* and
//! restart unhealthy nodes via systemd.

use std::path::PathBuf;

use clap::Parser;
use mana_supervisor::actuator::{Actuator, DryRunActuator, SystemdActuator};
use mana_supervisor::{Supervisor, SupervisorConfig};

#[derive(Parser, Debug)]
#[command(
    name = "mana-supervisor",
    version = env!("CARGO_PKG_VERSION"),
    about = "Watch mana-vision nodes and restart on Fatal / pulse-stale events",
)]
struct Args {
    /// Path to the supervisor TOML config.  When omitted, runs with
    /// built-in defaults (every node is watched under the `OnFatal`
    /// policy and the `mana-{node_id}.service` unit template).
    #[arg(short, long)]
    config: Option<PathBuf>,

    /// Skip the actual `systemctl restart` and just log the decision.
    /// Wires a `DryRunActuator` so events still flow on
    /// `mana/events/<supervisor>`.
    #[arg(long)]
    dry_run: bool,

    /// Use the user systemd instance (`systemctl --user`).  Ignored
    /// with `--dry-run`.
    #[arg(long)]
    systemd_user: bool,

    /// Override `[supervisor].node_id` from the config.
    #[arg(long)]
    node_id: Option<String>,

    /// Override `[supervisor].discovery_interval_ms`.
    #[arg(long)]
    discovery_interval_ms: Option<u64>,

    /// Override `[supervisor].drain_interval_ms`.
    #[arg(long)]
    drain_interval_ms: Option<u64>,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init()
        .ok();

    let args = Args::parse();

    let mut cfg = if let Some(path) = &args.config {
        SupervisorConfig::from_path(path)
            .map_err(|e| anyhow::anyhow!("loading {}: {e}", path.display()))?
    } else {
        SupervisorConfig::default()
    };

    if let Some(id) = args.node_id {
        cfg.supervisor.node_id = id;
    }
    if let Some(v) = args.discovery_interval_ms {
        cfg.supervisor.discovery_interval_ms = v;
    }
    if let Some(v) = args.drain_interval_ms {
        cfg.supervisor.drain_interval_ms = v;
    }

    let actuator: Box<dyn Actuator> = if args.dry_run {
        Box::new(DryRunActuator::default())
    } else if args.systemd_user {
        Box::new(SystemdActuator::user())
    } else {
        Box::new(SystemdActuator::system())
    };

    eprintln!(
        "mana-supervisor: node_id={} dry_run={} systemd_user={} discovery={}ms drain={}ms",
        cfg.supervisor.node_id,
        args.dry_run,
        args.systemd_user,
        cfg.supervisor.discovery_interval_ms,
        cfg.supervisor.drain_interval_ms,
    );

    let mut sup = Supervisor::with_dry_run(cfg, actuator, args.dry_run)?;
    sup.run_forever()
}
