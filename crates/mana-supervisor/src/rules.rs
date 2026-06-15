//! Rule engine: translate (state, observation) tuples into restart
//! reasons.  Pure functions — no I/O — to keep tests trivial.

use crate::config::{RestartPolicy, SupervisorGlobal};
use crate::state::{NodeState, RestartReason};

use std::time::{Duration, Instant};

/// An observation handed to the rule engine.
#[derive(Debug, Clone)]
pub enum Observation {
    /// An event arrived on `mana/events/<node>`.
    Event {
        /// `EventLevel` as exposed by `mana-bus` — `0=Info, 1=Warn, 2=Error, 3=Fatal`.
        level: u8,
        /// Source string (e.g. `"inference"`).
        source: String,
        /// Free-form message body.
        message: String,
    },
    /// A pulse snapshot arrived on `mana/pulse/<node>`.
    Pulse,
    /// Discovery polled — caller passes the current wall-clock time.
    Tick,
}

/// Evaluate observations + state under `policy` and produce a
/// [`RestartReason`] when a restart is warranted.
///
/// Side-effects (cooldown, mark_restarted, record_error) live in the
/// caller — this function only *decides*.
pub fn evaluate(
    policy: RestartPolicy,
    state: &NodeState,
    cfg: &SupervisorGlobal,
    obs: &Observation,
    now: Instant,
) -> Option<RestartReason> {
    if policy == RestartPolicy::Manual {
        return None;
    }

    match obs {
        Observation::Event {
            level,
            source,
            message,
        } => {
            // Fatal trigger.
            if *level == 3
                && cfg.restart_on_fatal
                && matches!(policy, RestartPolicy::OnFatal | RestartPolicy::Any)
            {
                return Some(RestartReason::Fatal {
                    source: source.clone(),
                    message: message.clone(),
                });
            }
            // Error-rate trigger — fires when the count *including this
            // event* would cross the threshold.  Caller is expected to
            // call `state.record_error(now, window_s)` before invoking
            // `evaluate` for the Error case.
            if *level == 2 && cfg.restart_on_error_count > 0 && matches!(policy, RestartPolicy::Any)
            {
                let count = state.error_window.len() as u32;
                if count >= cfg.restart_on_error_count {
                    return Some(RestartReason::ErrorRate {
                        count,
                        window_s: cfg.restart_on_error_window_s,
                    });
                }
            }
            None
        }
        Observation::Pulse => None,
        Observation::Tick => {
            if !cfg.restart_on_pulse_stale {
                return None;
            }
            if !matches!(policy, RestartPolicy::OnPulseStale | RestartPolicy::Any) {
                return None;
            }
            let Some(last) = state.last_pulse else {
                // Never had a pulse — we don't know whether the node
                // even *uses* pulse, so don't restart.
                return None;
            };
            let stale_for = now.duration_since(last);
            if stale_for >= Duration::from_secs(cfg.pulse_stale_after_s) {
                Some(RestartReason::PulseStale {
                    stale_for_s: stale_for.as_secs(),
                })
            } else {
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn cfg() -> SupervisorGlobal {
        SupervisorGlobal::default()
    }

    #[test]
    fn fatal_triggers_under_on_fatal_policy() {
        let now = Instant::now();
        let state = NodeState::new(now);
        let obs = Observation::Event {
            level: 3,
            source: "inference".into(),
            message: "OOM".into(),
        };
        let reason = evaluate(RestartPolicy::OnFatal, &state, &cfg(), &obs, now);
        assert!(matches!(reason, Some(RestartReason::Fatal { .. })));
    }

    #[test]
    fn fatal_ignored_under_manual_policy() {
        let now = Instant::now();
        let state = NodeState::new(now);
        let obs = Observation::Event {
            level: 3,
            source: "inference".into(),
            message: "OOM".into(),
        };
        assert!(evaluate(RestartPolicy::Manual, &state, &cfg(), &obs, now).is_none());
    }

    #[test]
    fn error_rate_fires_at_threshold_under_any() {
        let now = Instant::now();
        let mut state = NodeState::new(now);
        let global = SupervisorGlobal {
            restart_on_error_count: 3,
            restart_on_error_window_s: 60,
            ..cfg()
        };
        let obs = Observation::Event {
            level: 2,
            source: "decode".into(),
            message: "frame drop".into(),
        };

        // 1st, 2nd errors — no restart yet.
        for _ in 0..2 {
            state.record_error(now, 60);
            assert!(evaluate(RestartPolicy::Any, &state, &global, &obs, now).is_none());
        }
        // 3rd error — should trigger.
        state.record_error(now, 60);
        let reason = evaluate(RestartPolicy::Any, &state, &global, &obs, now);
        assert!(matches!(
            reason,
            Some(RestartReason::ErrorRate { count: 3, .. })
        ));
    }

    #[test]
    fn pulse_stale_requires_prior_pulse() {
        let now = Instant::now();
        let state = NodeState::new(now);
        let obs = Observation::Tick;
        // No pulse recorded → no restart even after the window.
        let future = now + Duration::from_secs(100);
        assert!(evaluate(RestartPolicy::OnPulseStale, &state, &cfg(), &obs, future).is_none());
    }

    #[test]
    fn pulse_stale_fires_after_window() {
        let now = Instant::now();
        let mut state = NodeState::new(now);
        state.record_pulse(now);
        let global = SupervisorGlobal {
            pulse_stale_after_s: 5,
            ..cfg()
        };
        let future = now + Duration::from_secs(6);
        let reason = evaluate(
            RestartPolicy::OnPulseStale,
            &state,
            &global,
            &Observation::Tick,
            future,
        );
        assert!(matches!(reason, Some(RestartReason::PulseStale { .. })));
    }
}
