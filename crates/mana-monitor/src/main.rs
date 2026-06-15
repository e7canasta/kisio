//! mana-monitor CLI — full-screen terminal UI for the bus.
//!
//! ```sh
//! cargo run --bin mana-monitor
//! ```
//!
//! Loop topology:
//!
//! 1. Bus watcher mutates the private [`AppState`].
//! 2. We [`capture`] an immutable [`Snapshot`] (cheap `Arc` clone).
//! 3. Renderer reads only the snapshot — same single thread, but the
//!    type system separates the mutating path from the rendering path.
//!
//! See `snapshot.rs` for the "why no thread" note.

use std::io::{self, IsTerminal, Stdout};
use std::time::{Duration, Instant};

use clap::Parser;
use crossterm::{
    event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use mana_monitor::app::AppState;
use mana_monitor::bus::BusWatcher;
use mana_monitor::snapshot::SnapshotExt;
use mana_monitor::ui;
use ratatui::{backend::CrosstermBackend, Terminal};

#[derive(Parser, Debug)]
#[command(
    name = "mana-monitor",
    version = env!("CARGO_PKG_VERSION"),
    about = "Live terminal panel for mana-vision bus traffic",
)]
struct Args {
    /// Discovery poll interval in milliseconds.
    #[arg(long, default_value = "1000")]
    discovery_interval_ms: u64,

    /// Render redraw cadence in milliseconds.
    #[arg(long, default_value = "100")]
    draw_interval_ms: u64,

    /// Cap on the in-memory events ring.
    #[arg(long, default_value = "1000")]
    events_cap: usize,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let mut terminal = init_terminal()?;
    let res = run(&mut terminal, args);
    let restore_err = restore_terminal(&mut terminal).err();
    if let Some(e) = restore_err {
        eprintln!("warning: terminal restore failed: {e}");
    }
    res
}

fn init_terminal() -> anyhow::Result<Terminal<CrosstermBackend<Stdout>>> {
    if !io::stdout().is_terminal() {
        anyhow::bail!(
            "mana-monitor needs a real TTY on stdout — \
             run it directly in a terminal, not in a pipe / nohup / CI runner"
        );
    }
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let backend = CrosstermBackend::new(stdout);
    Ok(Terminal::new(backend)?)
}

fn restore_terminal(t: &mut Terminal<CrosstermBackend<Stdout>>) -> anyhow::Result<()> {
    disable_raw_mode()?;
    execute!(t.backend_mut(), LeaveAlternateScreen, DisableMouseCapture)?;
    t.show_cursor()?;
    Ok(())
}

fn run(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    args: Args,
) -> anyhow::Result<()> {
    let mut watcher = BusWatcher::new(Duration::from_millis(args.discovery_interval_ms))?;
    let mut state = AppState::default();
    state.ring.cap = args.events_cap;
    let start = Instant::now();
    let draw_every = Duration::from_millis(args.draw_interval_ms);

    loop {
        watcher.tick(&mut state);
        state.stats.uptime_s = start.elapsed().as_secs();

        // Capture an immutable snapshot for the renderer — the type
        // system enforces "draw reads values, not mutable state".
        let snapshot = state.capture();
        terminal.draw(|f| ui::draw(f, &snapshot))?;
        drop(snapshot);

        let deadline = Instant::now() + draw_every;
        loop {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let remaining = deadline - now;
            if event::poll(remaining)? {
                if let Event::Key(k) = event::read()? {
                    if k.kind != KeyEventKind::Press {
                        continue;
                    }
                    match k.code {
                        KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                        KeyCode::Char('p') => state.ring.paused = !state.ring.paused,
                        KeyCode::Up | KeyCode::Char('k') => state.move_selection(-1),
                        KeyCode::Down | KeyCode::Char('j') => state.move_selection(1),
                        KeyCode::PageUp => state.move_selection(-10),
                        KeyCode::PageDown => state.move_selection(10),
                        KeyCode::Home => {
                            let ids: Vec<mana_monitor::NodeId> =
                                state.nodes.keys().cloned().collect();
                            state.selection.first(&ids);
                        }
                        KeyCode::End => {
                            let ids: Vec<mana_monitor::NodeId> =
                                state.nodes.keys().cloned().collect();
                            state.selection.last(&ids);
                        }
                        KeyCode::Char('c') if k.modifiers.contains(event::KeyModifiers::CONTROL) => {
                            return Ok(());
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}
