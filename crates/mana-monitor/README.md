# mana-monitor

Live terminal panel for the mana-vision bus.

Roughly: `rqt_console` + `rqt_graph` + `rqt_top` from ROS, collapsed
into one TUI screen.  Subscribes to every discovered
`mana/{events,detections,pulse}/*` on the local host and renders them
side-by-side.  No config, no daemons, runs anywhere the bus runs.

## Layout

```text
┌─ nodes (3) ──────────────┬─ detail ──────────────────────────────────┐
│ > [E   ] supervisor      │ node     cam_north                        │
│   [EDP ] cam_north       │ kinds    detections, events, pulse        │
│   [EDP ] cam_south       │ last det 4 boxes (912 msgs)               │
│                          │                                           │
│                          │ counters                                  │
│                          │   frames_in              1234             │
│                          │   detections_total       3791             │
│                          │                                           │
│                          │ histograms (mean / p95)                   │
│                          │   inference_ms        18.42 /    27.11    │
│                          │   postprocess_ms       2.13 /     4.05    │
├──────────────────────────┴───────────────────────────────────────────┤
│ events (47)                                                          │
│ FATAL cam_north             inference      OOM                       │
│  INFO supervisor            supervisor     restarted cam_north …     │
│  WARN cam_south             decode         frame drop                │
│  INFO recorder              recorder       session started: …        │
│  …                                                                   │
└──────────────────────────────────────────────────────────────────────┘
 ↑↓ nav · p pause · q quit · uptime=42s · discovery=3ms
```

The `[EDP]` tag shows which kinds each node publishes:
**E**=events, **D**=detections, **P**=pulse.

## Keymap

| Key | Action |
|---|---|
| `↑` `k` | Move sidebar cursor up |
| `↓` `j` | Move sidebar cursor down |
| `PgUp` `PgDn` | Jump 10 nodes |
| `Home` `End` | First / last node |
| `p` | Pause the events feed (discovery keeps running) |
| `q` `Esc` `Ctrl-C` | Quit |

## Quick start

```sh
# Bring up something to watch
cargo run -p mana-bus --example echo -- pub cam_demo &
cargo run -p mana-supervisor --example smoke &

# Open the monitor
cargo run --bin mana-monitor
```

## Configuration

CLI flags only — no TOML:

- `--discovery-interval-ms <N>` — re-poll discovery every N ms (default 1000)
- `--draw-interval-ms <N>`      — redraw cadence (default 100)
- `--events-cap <N>`            — events ring size (default 1000)

## Build

The crate lives outside the main workspace (same pattern as
`mana-recorder`) so `ratatui` + `crossterm` don't bleed into the
engine's build graph.

```sh
cd crates/mana-monitor
cargo build --release
```

## Tests

```sh
cargo test
```

Pure-logic tests on the event ring + selection cursor — no terminal
required.
