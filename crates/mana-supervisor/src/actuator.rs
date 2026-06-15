//! Pluggable restart actuators.
//!
//! - [`SystemdActuator`] invokes `systemctl restart <unit>` (optionally
//!   `--user`).  Failures are surfaced with the unit name and stderr.
//! - [`DryRunActuator`] just logs — used in `--dry-run` and tests so we
//!   can validate the rule pipeline without touching real services.
//!
//! Both implement the [`Actuator`] trait, which the supervisor keeps as
//! a `Box<dyn Actuator>`.

use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Anything that can attempt to restart a unit by name.
pub trait Actuator: Send + Sync {
    /// Restart `unit`.  Implementations should be idempotent w.r.t.
    /// repeated calls — the cooldown lives in the supervisor.
    fn restart(&self, unit: &str) -> Result<(), ActuatorError>;
}

/// Failure modes when an actuator tries to restart a unit.
#[derive(Debug, thiserror::Error)]
pub enum ActuatorError {
    /// `systemctl` returned a non-zero exit status.
    #[error("systemctl restart {unit} failed (exit={code:?}): {stderr}")]
    SystemctlFailed {
        /// Unit name that was attempted.
        unit: String,
        /// Process exit code if available.
        code: Option<i32>,
        /// stderr captured from the process.
        stderr: String,
    },
    /// Failed to spawn `systemctl` at all.
    #[error("spawn systemctl: {0}")]
    Spawn(#[source] std::io::Error),
}

/// `systemctl restart <unit>` actuator.
#[derive(Debug, Clone)]
pub struct SystemdActuator {
    /// When true, pass `--user` to operate on the user instance.
    pub user: bool,
}

impl SystemdActuator {
    /// System-instance actuator (`systemctl restart …`).
    pub fn system() -> Self {
        Self { user: false }
    }
    /// User-instance actuator (`systemctl --user restart …`).
    pub fn user() -> Self {
        Self { user: true }
    }
}

impl Actuator for SystemdActuator {
    fn restart(&self, unit: &str) -> Result<(), ActuatorError> {
        let mut cmd = Command::new("systemctl");
        if self.user {
            cmd.arg("--user");
        }
        cmd.args(["restart", unit]);
        let out = cmd.output().map_err(ActuatorError::Spawn)?;
        if out.status.success() {
            Ok(())
        } else {
            Err(ActuatorError::SystemctlFailed {
                unit: unit.to_string(),
                code: out.status.code(),
                stderr: String::from_utf8_lossy(&out.stderr).trim().to_string(),
            })
        }
    }
}

/// Logs the would-be restart and counts calls.  Never invokes systemd.
#[derive(Debug, Default)]
pub struct DryRunActuator {
    invocations: AtomicUsize,
}

impl DryRunActuator {
    /// How many times `restart` has been called.
    pub fn invocations(&self) -> usize {
        self.invocations.load(Ordering::SeqCst)
    }
}

impl Actuator for DryRunActuator {
    fn restart(&self, unit: &str) -> Result<(), ActuatorError> {
        self.invocations.fetch_add(1, Ordering::SeqCst);
        tracing::warn!(unit, "dry-run: would systemctl restart");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dryrun_counts_calls() {
        let a = DryRunActuator::default();
        a.restart("foo.service").unwrap();
        a.restart("bar.service").unwrap();
        assert_eq!(a.invocations(), 2);
    }
}
