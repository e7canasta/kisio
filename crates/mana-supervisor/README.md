# mana-supervisor

Health watchdog for mana-vision nodes.

The supervisor sits on the local iceoryx2 SHM bus, discovers every
`mana/events/<node>` and `mana/pulse/<node>` topic, and decides when a
node is sick enough to warrant a restart.  Restarts are delegated to a
pluggable [`Actuator`](src/actuator.rs) — `SystemdActuator` invokes
`systemctl restart <unit>`; `DryRunActuator` just logs.

## Quick start

```sh
# 1) Drop a config in ./configs/supervisor.toml
cargo run -p mana-supervisor -- --config configs/supervisor.toml --dry-run

# 2) From another terminal, inject a Fatal event:
cargo run -p mana-bus --example echo -- events-pub-level fatal cam_north "OOM"

# 3) Supervisor logs:
#    WARN node_id=cam_north unit=mana-cam_north.service category=fatal dry_run=true restarting
```

## Rules

| Rule | Trigger | Policy filter |
|---|---|---|
| `Fatal` | one `CriticalEventMsg` with `level=Fatal` | `on-fatal`, `any` |
| `ErrorRate` | `restart_on_error_count` errors within `restart_on_error_window_s` | `any` |
| `PulseStale` | no pulse for `pulse_stale_after_s` after at least one was seen | `on-pulse-stale`, `any` |

A `min_restart_interval_s` cooldown gates every restart per node.

## Reported events

The supervisor publishes its own events on `mana/events/<supervisor.node_id>`:

- `info  discovered <node>` — new node entered discovery
- `info  gone <node>` — node disappeared from discovery
- `info  cooldown <node>: category=<cat>` — rule fired but cooldown blocked it
- `warn  restarted <node>: unit=<u> category=<cat>` — restart succeeded
- `warn  dry-run restart …` — same, but in dry-run mode
- `error restart FAILED <node>: unit=<u> category=<cat> err=<…>` — actuator failed

Downstream tools (`mana-recorder`, TUI, second supervisor) can subscribe
to that topic for a full audit trail.

## Configuration

See [`configs/supervisor.toml`](../../configs/supervisor.toml) for a
fully-commented sample.  Without `--config`, sane defaults apply and
every discovered node falls under the `OnFatal` policy with unit
`mana-{node_id}.service`.

CLI overrides:

- `--dry-run` — swap the actuator for `DryRunActuator`
- `--systemd-user` — use `systemctl --user`
- `--node-id <id>` — override `[supervisor].node_id`
- `--discovery-interval-ms <ms>`, `--drain-interval-ms <ms>` — tune the loop

## Footprint

The supervisor opens **one events subscriber + one optional pulse
subscriber per discovered node** — both small fixed-size SHM segments
(under ~30 KB per slot, 8 slots each).  Even with 32 watched nodes you
sit under 16 MB of SHM.
