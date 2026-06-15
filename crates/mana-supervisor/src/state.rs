//! Per-node runtime state held by the supervisor.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Why a restart was triggered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RestartReason {
    /// A `Fatal` event arrived.
    Fatal {
        /// Optional event source string (e.g. `"inference"`).
        source: String,
        /// Free-form message attached to the event.
        message: String,
    },
    /// More errors arrived in the sliding window than configured.
    ErrorRate {
        /// Number of errors counted in the window.
        count: u32,
        /// Window size in seconds.
        window_s: u64,
    },
    /// No pulse snapshot arrived for `stale_for_s` seconds.
    PulseStale {
        /// How long the node has been silent.
        stale_for_s: u64,
    },
}

impl RestartReason {
    /// Short textual category used in event messages and logs.
    pub fn category(&self) -> &'static str {
        match self {
            RestartReason::Fatal { .. } => "fatal",
            RestartReason::ErrorRate { .. } => "error-rate",
            RestartReason::PulseStale { .. } => "pulse-stale",
        }
    }
}

/// Per-node tracked state.
#[derive(Debug)]
pub struct NodeState {
    /// Last time we *saw* the node alive on discovery.
    pub last_seen: Instant,
    /// Last time we received a pulse snapshot (None until first pulse).
    pub last_pulse: Option<Instant>,
    /// Timestamps of recent Error events (sliding window).
    pub error_window: VecDeque<Instant>,
    /// Last time we asked the actuator to restart this node — used to
    /// gate the cooldown.
    pub last_restart: Option<Instant>,
    /// How many times this node has been restarted since the supervisor
    /// started.
    pub restart_count: u32,
}

impl NodeState {
    /// Fresh state for a newly discovered node.
    pub fn new(now: Instant) -> Self {
        Self {
            last_seen: now,
            last_pulse: None,
            error_window: VecDeque::new(),
            last_restart: None,
            restart_count: 0,
        }
    }

    /// Record an Error event at `now`, then trim out anything older
    /// than `window_s`.
    pub fn record_error(&mut self, now: Instant, window_s: u64) {
        self.error_window.push_back(now);
        let cutoff = Duration::from_secs(window_s);
        while let Some(front) = self.error_window.front() {
            if now.duration_since(*front) > cutoff {
                self.error_window.pop_front();
            } else {
                break;
            }
        }
    }

    /// Record a pulse arrival.
    pub fn record_pulse(&mut self, now: Instant) {
        self.last_pulse = Some(now);
    }

    /// True if the cooldown window has elapsed (or no restart has
    /// happened yet).
    pub fn cooldown_elapsed(&self, now: Instant, min_interval_s: u64) -> bool {
        match self.last_restart {
            None => true,
            Some(t) => now.duration_since(t) >= Duration::from_secs(min_interval_s),
        }
    }

    /// Mark a restart at `now`.
    pub fn mark_restarted(&mut self, now: Instant) {
        self.last_restart = Some(now);
        self.restart_count += 1;
    }
}
