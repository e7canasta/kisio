//! Ratatui drawing layer — three panels + status bar.
//!
//! Layout:
//!
//! ```text
//! ┌─ nodes ─────┬─ detail ──────────────────────────────┐
//! │ > cam_north │ counters / histograms / last det      │
//! │   cam_south │                                       │
//! ├─────────────┴───────────────────────────────────────┤
//! │ events feed (color by level)                        │
//! └─────────────────────────────────────────────────────┘
//!  ↑↓ nav · p pause · q quit · uptime=…s discovery=…ms
//! ```

use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, List, ListItem, ListState, Paragraph, Wrap},
    Frame,
};

use crate::app::AppState;
use crate::domain::{Alarm, Severity};
use crate::snapshot::Snapshot;

/// Render the whole UI for one frame.  Takes a [`Snapshot`] so the
/// type system enforces "renderer reads values, not the mutable
/// state".
pub fn draw(f: &mut Frame, snapshot: &Snapshot) {
    let state: &AppState = snapshot.as_ref();
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(8),    // top half (sidebar + detail)
            Constraint::Min(6),    // events feed grows with the window
            Constraint::Length(1), // status bar
        ])
        .split(f.area());

    let top = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Length(28),       // sidebar
            Constraint::Min(20),          // detail
        ])
        .split(outer[0]);

    draw_sidebar(f, top[0], state);
    draw_detail(f, top[1], state);
    draw_events(f, outer[1], state);
    draw_status(f, outer[2], state);
}

fn draw_sidebar(f: &mut Frame, area: Rect, state: &AppState) {
    let items: Vec<ListItem> = state
        .nodes
        .iter()
        .map(|(id, v)| {
            let mut tag = String::new();
            for k in &v.kinds {
                match k.as_str() {
                    "events" => tag.push('E'),
                    "detections" => tag.push('D'),
                    "pulse" => tag.push('P'),
                    _ => {}
                }
            }
            let line = Line::from(vec![
                Span::styled(format!("[{tag:<3}] "), Style::default().fg(Color::DarkGray)),
                Span::raw(id.to_string()),
            ]);
            ListItem::new(line)
        })
        .collect();
    let total = state.nodes.len();
    let title = format!(" nodes ({total}) ");
    let list = List::new(items)
        .block(Block::default().borders(Borders::ALL).title(title))
        .highlight_style(
            Style::default()
                .add_modifier(Modifier::BOLD)
                .bg(Color::DarkGray),
        )
        .highlight_symbol("> ");
    let mut s = ListState::default();
    if total > 0 {
        s.select(Some(state.selection.idx));
    }
    f.render_stateful_widget(list, area, &mut s);
}

fn draw_detail(f: &mut Frame, area: Rect, state: &AppState) {
    let block = Block::default().borders(Borders::ALL).title(" detail ");
    let Some((node_id, view)) = state.selected_node() else {
        let p = Paragraph::new("no nodes yet — waiting for discovery")
            .style(Style::default().fg(Color::DarkGray))
            .block(block);
        f.render_widget(p, area);
        return;
    };

    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(vec![
        Span::styled("node     ", Style::default().fg(Color::DarkGray)),
        Span::styled(node_id.to_string(), Style::default().add_modifier(Modifier::BOLD)),
    ]));
    lines.push(Line::from(vec![
        Span::styled("kinds    ", Style::default().fg(Color::DarkGray)),
        Span::raw(view.kinds.join(", ")),
    ]));
    if let Some(c) = view.last_det_count {
        lines.push(Line::from(vec![
            Span::styled("last det ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!("{c} boxes ({} msgs)", view.det_msgs)),
        ]));
    }
    if let Some(ts) = view.last_pulse_ts {
        lines.push(Line::from(vec![
            Span::styled("last pulse ", Style::default().fg(Color::DarkGray)),
            Span::raw(humanize_ago(ts)),
        ]));
    }

    if !view.counters.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "counters",
            Style::default().fg(Color::Yellow),
        )));
        for (name, total) in view.counters.iter().take(8) {
            lines.push(Line::from(vec![
                Span::raw(format!("  {name:<24} ")),
                Span::raw(format!("{total:>12}")),
            ]));
        }
    }
    if !view.histograms.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "histograms (mean / p95)",
            Style::default().fg(Color::Yellow),
        )));
        for (name, mean, p95) in view.histograms.iter().take(8) {
            lines.push(Line::from(vec![
                Span::raw(format!("  {name:<24} ")),
                Span::raw(format!("{mean:>8.2} / {p95:>8.2}")),
            ]));
        }
    }

    let p = Paragraph::new(lines).block(block).wrap(Wrap { trim: false });
    f.render_widget(p, area);
}

fn draw_events(f: &mut Frame, area: Rect, state: &AppState) {
    // Take the last N events that fit; ratatui will clip if we render
    // more than the height.
    let cap = area.height.saturating_sub(2) as usize; // borders
    let take = cap.max(1);
    let items: Vec<ListItem> = state
        .ring
        .items
        .iter()
        .rev()
        .take(take)
        .map(format_event_item)
        .collect();
    let title = if state.ring.paused {
        format!(" events ({}  [PAUSED]) ", state.ring.items.len())
    } else {
        format!(" events ({}) ", state.ring.items.len())
    };
    let list = List::new(items).block(Block::default().borders(Borders::ALL).title(title));
    f.render_widget(list, area);
}

fn format_event_item(a: &Alarm) -> ListItem<'static> {
    let color = match a.severity {
        Severity::Fatal => Color::Magenta,
        Severity::Error => Color::Red,
        Severity::Warn => Color::Yellow,
        Severity::Info => Color::Green,
    };
    let line = Line::from(vec![
        Span::styled(
            format!("{} ", a.severity.label()),
            Style::default().fg(color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("{:<20} ", truncate(a.node.as_ref(), 20)),
            Style::default().fg(Color::Cyan),
        ),
        Span::styled(
            format!("{:<14} ", truncate(&a.source, 14)),
            Style::default().fg(Color::DarkGray),
        ),
        Span::raw(a.message.clone()),
    ]);
    ListItem::new(line)
}

/// Convert a unix-nanosecond timestamp to a `"5s ago"` / `"3m ago"`
/// label.  Wall-clock based — if the producer's clock is skewed the
/// label will reflect the skew (mostly fine for an operator view).
fn humanize_ago(ts_ns: u64) -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    if ts_ns == 0 {
        return "never".into();
    }
    if ts_ns > now_ns {
        // Future timestamp — clock skew.  Render the skew so the user
        // sees the problem rather than a confusing "0s ago".
        let skew_s = (ts_ns - now_ns) / 1_000_000_000;
        return format!("in {skew_s}s (clock skew?)");
    }
    let dt_ns = now_ns - ts_ns;
    let dt_s = dt_ns / 1_000_000_000;
    if dt_s < 1 {
        let ms = dt_ns / 1_000_000;
        format!("{ms}ms ago")
    } else if dt_s < 60 {
        format!("{dt_s}s ago")
    } else if dt_s < 3600 {
        format!("{}m{}s ago", dt_s / 60, dt_s % 60)
    } else {
        format!("{}h{}m ago", dt_s / 3600, (dt_s % 3600) / 60)
    }
}

/// UTF-8-safe truncate to `max` *characters* — `&str[..n]` slices by
/// bytes and would panic mid-codepoint on accented input (e.g.
/// `"detección"`).
fn truncate(s: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::truncate;

    #[test]
    fn truncate_short_string_passthrough() {
        assert_eq!(truncate("hi", 8), "hi");
    }

    #[test]
    fn truncate_keeps_utf8_boundary() {
        // 9 chars, "detección" — cutting by bytes would split the 'ó'.
        let s = "detección";
        let t = truncate(s, 6);
        assert!(t.chars().count() <= 6);
        // Must still be valid UTF-8 (otherwise this line would panic).
        let _check: &str = &t;
        assert!(t.ends_with('…'));
    }

    #[test]
    fn truncate_zero_returns_empty() {
        assert_eq!(truncate("anything", 0), "");
    }
}

fn draw_status(f: &mut Frame, area: Rect, state: &AppState) {
    let (warn, err, fatal) = state.ring.counts_by_severity();
    let pause = if state.ring.paused { " · PAUSED" } else { "" };
    let text = format!(
        " ↑↓ nav · p pause · q quit · uptime={}s · discovery={}ms · events={} (warn={} err={} fatal={}){}",
        state.stats.uptime_s,
        state.stats.last_discovery_ms,
        state.ring.items.len(),
        warn,
        err,
        fatal,
        pause,
    );
    let p = Paragraph::new(Span::styled(
        text,
        Style::default().fg(Color::Black).bg(Color::Gray),
    ));
    f.render_widget(p, area);
}
